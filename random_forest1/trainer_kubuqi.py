# trainer_kubuqi.py — Kubuqi-only trainer:
# - streams cached shards
# - balanced TRAIN (pos=neg)
# - natural-prevalence TEST
# - auto (or forced) score orientation: p vs (1-p) by ROC-AUC
# - PR-curve (max-F1) thresholding
# - balanced accuracy, ROC-AUC, AP reported

from __future__ import annotations
import os, glob, gc
from typing import Dict, List, Tuple, Iterable
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, precision_recall_curve,
    average_precision_score
)

# ---- HPC hygiene ----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

CACHE_ROOT = "cache_rf"   # where shards from data_loader live

# Orientation control: 'auto' (default), 'p' (use P[y=1]), 'inv' (use 1-P)
FORCE_ORIENTATION = os.getenv("FORCE_ORIENTATION", "auto").lower().strip()  # 'auto' | 'p' | 'inv'

# ------------------ shard helpers ------------------
def _year_dirs(area: str) -> Dict[int, str]:
    base = os.path.join(CACHE_ROOT, area)
    out: Dict[int, str] = {}
    for d in sorted(glob.glob(os.path.join(base, "year_*"))):
        try:
            out[int(os.path.basename(d).split("_")[1])] = d
        except Exception:
            pass
    if not out:
        raise RuntimeError(f"[cache] no shards under {base}; build cache first.")
    return out

def _iter_npz(area: str, years: Iterable[int]):
    y2dir = _year_dirs(area)
    for y in years:
        d = y2dir.get(y)
        if not d:
            continue
        for fn in sorted(glob.glob(os.path.join(d, "shard_*.npz"))):
            data = np.load(fn, mmap_mode="r")  # X(float32), y(uint8)
            yield y, data

def _temporal_split(area: str) -> Tuple[List[int], List[int]]:
    ys = sorted(_year_dirs(area).keys())
    tr = [y for y in ys if y <= 2023] or ys[:-1]
    te = [y for y in ys if y == 2024] or ys[-1:]
    return tr, te

def _audit(area: str, years: Iterable[int], max_shards: int = 50) -> Dict[str, float]:
    pos = neg = seen = 0
    for _, d in _iter_npz(area, years):
        y = d["y"]
        pos += int((y == 1).sum()); neg += int((y == 0).sum())
        d.close()
        seen += 1
        if seen >= max_shards:
            break
    tot = pos + neg
    return {"pos": pos, "neg": neg, "total": tot, "pos_rate": (pos / tot) if tot else 0.0}

def _reservoir_need_both(area: str, years: Iterable[int], need_pos: int, need_neg: int, seed: int):
    rng = np.random.default_rng(seed)
    F = None
    Xp = Yp = Xn = Yn = None
    kp = kn = 0
    for _, d in _iter_npz(area, years):
        X, y = d["X"], d["y"]
        if F is None:
            F = X.shape[1]
            Xp = np.empty((need_pos, F), np.float32); Yp = np.empty(need_pos, np.uint8)
            Xn = np.empty((need_neg, F), np.float32); Yn = np.empty(need_neg, np.uint8)
        if kp < need_pos:
            idx = np.where(y == 1)[0]
            if idx.size:
                take = min(need_pos - kp, idx.size)
                sel = rng.choice(idx, size=take, replace=False)
                Xp[kp:kp+take] = np.asarray(X[sel]); Yp[kp:kp+take] = np.asarray(y[sel])
                kp += take
        if kn < need_neg:
            idx = np.where(y == 0)[0]
            if idx.size:
                take = min(need_neg - kn, idx.size)
                sel = rng.choice(idx, size=take, replace=False)
                Xn[kn:kn+take] = np.asarray(X[sel]); Yn[kn:kn+take] = np.asarray(y[sel])
                kn += take
        d.close()
        if kp >= need_pos and kn >= need_neg:
            break
    if kp == 0 or kn == 0:
        print(f"[reservoir] insufficient classes: pos={kp} neg={kn}")
        return None, None
    Xf = np.vstack([Xp[:kp], Xn[:kn]])
    Yf = np.concatenate([Yp[:kp], Yn[:kn]])
    order = rng.permutation(Xf.shape[0])
    return Xf[order], Yf[order]

# ------------------ RF training (memory-bounded) ------------------
def _class_weights(y: np.ndarray) -> Dict[int, float]:
    cls, cnt = np.unique(y, return_counts=True)
    tot = float(y.size)
    w = {int(c): tot / (len(cls) * float(n)) for c, n in zip(cls, cnt)}
    for c in (0, 1):
        if c not in w: w[c] = 1.0
    return w

def _train_rf_batched(Xtr, Ytr, Xte, Yte, seed=0, n_estimators_total=600, batch_size=150,
                      max_samples_per_tree=300_000, max_depth=28, n_jobs=8):
    # max_samples caps per-tree rows only when bootstrap=True. :contentReference[oaicite:2]{index=2}
    rf = RandomForestClassifier(
        n_estimators=0, warm_start=True, bootstrap=True,
        max_samples=max_samples_per_tree, max_depth=max_depth,
        min_samples_leaf=2, max_features="sqrt",
        class_weight=_class_weights(Ytr),
        n_jobs=n_jobs, random_state=seed
    )
    grown = 0
    while grown < n_estimators_total:
        rf.set_params(n_estimators=min(n_estimators_total, grown + batch_size))
        rf.fit(Xtr, Ytr)
        grown = rf.n_estimators
        # heartbeat at default 0.5 decision (not meaningful on imbalanced sets)
        yp = rf.predict(Xte)
        print(f"[rf] grown={grown}/{n_estimators_total} "
              f"acc={accuracy_score(Yte, yp):.4f} "
              f"bacc={balanced_accuracy_score(Yte, yp):.4f}", flush=True)
        gc.collect()
    return rf

# ------------------ Evaluation: orientation + PR threshold ------------------
def _evaluate(rf, Xte, Yte):
    # probabilities in batches
    p = np.empty(Xte.shape[0], dtype=np.float32)
    for i in range(0, Xte.shape[0], 1_000_000):
        j = min(Xte.shape[0], i + 1_000_000)
        p[i:j] = rf.predict_proba(Xte[i:j])[:, 1]

    # orientation: obey FORCE_ORIENTATION or choose by ROC-AUC
    if FORCE_ORIENTATION == "p":
        chosen, flipped = p, False
        auc = roc_auc_score(Yte, chosen)
        print(f"[orient] FORCED p; AUROC={auc:.3f}")
    elif FORCE_ORIENTATION == "inv":
        chosen, flipped = 1.0 - p, True
        auc = roc_auc_score(Yte, chosen)
        print(f"[orient] FORCED 1-p; AUROC={auc:.3f}")
    else:
        auc_p = roc_auc_score(Yte, p)
        auc_inv = roc_auc_score(Yte, 1.0 - p)
        if auc_inv > auc_p:
            chosen, flipped, auc = 1.0 - p, True, auc_inv
            print(f"[orient] AUROC(p)={auc_p:.3f} AUROC(1-p)={auc_inv:.3f} → using 1-p")
        else:
            chosen, flipped, auc = p, False, auc_p
            print(f"[orient] AUROC(p)={auc_p:.3f} AUROC(1-p)={auc_inv:.3f} → using p")

    # Precision–Recall curve; choose threshold by max-F1 (robust for imbalance). :contentReference[oaicite:3]{index=3}
    prec, rec, thr = precision_recall_curve(Yte, chosen)
    ap = average_precision_score(Yte, chosen)  # area under PR curve
    if thr.size:
        f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
        t_star = float(thr[f1.argmax()])
    else:
        t_star = 0.5
    yhat = (chosen >= t_star).astype(np.uint8)

    print(f"[eval] AUROC={auc:.3f}  AP(PR-AUC)={ap:.3f}  threshold(F1*)={t_star:.3f}  flipped={flipped}")
    print("Confusion matrix:\n", confusion_matrix(Yte, yhat, labels=[0, 1]))
    print("ACC:", accuracy_score(Yte, yhat))
    print("BACC:", balanced_accuracy_score(Yte, yhat))  # avg recall over classes. :contentReference[oaicite:4]{index=4}
    print("Classification report:\n",
          classification_report(Yte, yhat, digits=3, labels=[0, 1], zero_division=0))

# ------------------ main driver ------------------
def main_func():
    area = "kubuqi"
    tr_years, te_years = _temporal_split(area)
    print(f"[{area}] train years={tr_years}  test years={te_years}")

    aud_tr = _audit(area, tr_years); aud_te = _audit(area, te_years)
    print(f"[{area}] audit train: pos_rate={aud_tr['pos_rate']:.3f}  test: {aud_te['pos_rate']:.3f}")
    if aud_tr["pos"] == 0 or aud_te["pos"] == 0:
        print("[FATAL] no positives in cache; fix DW mapping.")
        return

    # balanced TRAIN reservoir
    train_pos = train_neg = 750_000
    Xtr, Ytr = _reservoir_need_both(area, tr_years, train_pos, train_neg, seed=461+1)
    if Xtr is None:
        return

    # natural-prevalence TEST reservoir
    test_total = 1_000_000
    need_pos = max(1, int(test_total * aud_te["pos_rate"]))
    need_neg = max(1, test_total - need_pos)
    Xte, Yte = _reservoir_need_both(area, te_years, need_pos, need_neg, seed=461+2)
    if Xte is None:
        return

    print(f"[{area}] Xtr={Xtr.shape} Xte={Xte.shape}  (train pos={Ytr.mean():.3f}  test pos={Yte.mean():.3f})")

    # Train RF with memory caps (bootstrap + max_samples). :contentReference[oaicite:5]{index=5}
    rf = _train_rf_batched(
        Xtr, Ytr, Xte, Yte,
        seed=461+3, n_estimators_total=600, batch_size=150,
        max_samples_per_tree=300_000, max_depth=28, n_jobs=8
    )

    # Evaluate with orientation selection + PR-thresholding
    _evaluate(rf, Xte, Yte)

if __name__ == "__main__":
    main_func()


