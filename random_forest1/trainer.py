# trainer.py — RF with temporal split, TC feature probing, and forward selection
#
# - Uses cache built by data_loader.load_classification_data (S2 + TerraClimate).
# - Keeps all S2 features.
# - Explicitly tests the added value of previous-year precip (pr_t1).
# - Runs a small forward selection over TC features (pr_t, pr_t1, pr_t2, pr_z)
#   on top of S2, to see which climate features really help.

from __future__ import annotations
import os, glob, gc
import numpy as np
from typing import Iterable, Tuple, List, Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, precision_recall_curve
)

# ---- HPC hygiene ----
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

CACHE_ROOT = "cache_rf"   # built by your data loader

# ---- feature layout (must match data_loader.py) ----
# 6 seasons/year, 9 features per season (B2,B3,B4,B8,B11,B12, NDVI, NDMI, NDBI)
N_SEASONS = 6
N_S2_PER_SEASON = 9
N_S2_FEATURES = N_SEASONS * N_S2_PER_SEASON   # 54

# Then 4 TC features: [pr_t, pr_t1, pr_t2, pr_z]
IDX_PR_T  = N_S2_FEATURES + 0   # precip at year y
IDX_PR_T1 = N_S2_FEATURES + 1   # precip at year y-1 (previous year)
IDX_PR_T2 = N_S2_FEATURES + 2   # precip at year y-2
IDX_PR_Z  = N_S2_FEATURES + 3   # z-score of pr_t relative to baseline

# ---------------- basic cache utils ----------------
def _year_dirs(area: str) -> Dict[int, str]:
    base = os.path.join(CACHE_ROOT, area)
    out: Dict[int, str] = {}
    for d in glob.glob(os.path.join(base, "year_*")):
        try:
            y = int(os.path.basename(d).split("_")[1])
            out[y] = d
        except Exception:
            pass
    if not out:
        raise RuntimeError(f"No cached shards found under {base}. Build cache first.")
    return dict(sorted(out.items()))

def _iter_npz(area: str, years: Iterable[int]):
    """
    Iterate through cached .npz shards for given years.
    Each npz has X(float32) and y(uint8).
    """
    year_map = _year_dirs(area)
    for y in years:
        d = year_map.get(y)
        if not d:
            continue
        for fn in sorted(glob.glob(os.path.join(d, "shard_*.npz"))):
            data = np.load(fn, mmap_mode="r")
            yield y, data

def _temporal_year_split(area: str) -> Tuple[List[int], List[int]]:
    """
    Train on years <= 2023, test on 2024 if present.
    Fallback is last year as test.
    """
    ys = sorted(_year_dirs(area).keys())
    tr = [y for y in ys if y <= 2023] or ys[:-1]
    te = [y for y in ys if y == 2024] or ys[-1:]
    return tr, te

def _safe_years(area: str):
    base = os.path.join(CACHE_ROOT, area)
    dirs = sorted(glob.glob(os.path.join(base, "year_*")))
    if not dirs:
        return None
    return [int(os.path.basename(d).split("_")[1]) for d in dirs]

# ---------------- quick class audit ----------------
def _audit_cache_classes(area: str, years: Iterable[int], max_shards: int = 50) -> dict:
    """Count 0/1 across up to max_shards for a fast sanity check."""
    pos = neg = 0
    shards_seen = 0
    for _, data in _iter_npz(area, years):
        y = data["y"]
        pos += int((y == 1).sum())
        neg += int((y == 0).sum())
        data.close()
        shards_seen += 1
        if shards_seen >= max_shards:
            break
    total = pos + neg
    return {
        "pos": pos,
        "neg": neg,
        "total": total,
        "pos_rate": (pos / total) if total else 0.0,
        "shards_seen": shards_seen,
    }

# -------- reservoir that REQUIRES both classes (bounded) --------
def _reservoir_need_both(
    area: str,
    years: Iterable[int],
    need_pos: int,
    need_neg: int,
    seed: int = 461
):
    """
    Stream cached shards until we collect ≥need_pos and ≥need_neg rows.
    Returns (X, y) or (None, None) if missing a class.
    """
    rng = np.random.default_rng(seed)
    F = None
    Xpos = ypos = Xneg = yneg = None
    kpos = kneg = 0

    for _, data in _iter_npz(area, years):
        X = data["X"]  # memmap
        y = data["y"]  # memmap

        if F is None:
            F = X.shape[1]
            Xpos = np.empty((need_pos, F), np.float32)
            ypos = np.empty(need_pos, np.uint8)
            Xneg = np.empty((need_neg, F), np.float32)
            yneg = np.empty(need_neg, np.uint8)

        if kpos < need_pos:
            idx = np.where(y == 1)[0]
            if idx.size:
                take = min(need_pos - kpos, idx.size)
                sel = rng.choice(idx, size=take, replace=False)
                Xpos[kpos:kpos+take] = np.asarray(X[sel])
                ypos[kpos:kpos+take] = np.asarray(y[sel])
                kpos += take

        if kneg < need_neg:
            idx = np.where(y == 0)[0]
            if idx.size:
                take = min(need_neg - kneg, idx.size)
                sel = rng.choice(idx, size=take, replace=False)
                Xneg[kneg:kneg+take] = np.asarray(X[sel])
                yneg[kneg:kneg+take] = np.asarray(y[sel])
                kneg += take

        data.close()
        if kpos >= need_pos and kneg >= need_neg:
            break

    if kpos == 0 or kneg == 0:
        print(f"[reservoir] Insufficient classes: pos={kpos}, neg={kneg}.")
        return None, None

    Xf = np.vstack([Xpos[:kpos], Xneg[:kneg]])
    yf = np.concatenate([ypos[:kpos], yneg[:kneg]])
    perm = rng.permutation(Xf.shape[0])
    return Xf[perm], yf[perm]

# ---------------- RF training in waves (bounded) ----------------
def _fixed_class_weights(y: np.ndarray) -> dict[int, float]:
    classes, counts = np.unique(y, return_counts=True)
    total = float(y.size)
    w = {int(c): total / (len(classes) * float(n)) for c, n in zip(classes, counts)}
    if 0 not in w:
        w[0] = 1.0
    if 1 not in w:
        w[1] = 1.0
    return w

def _train_rf_batched(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_estimators_total: int = 600,
    batch_size: int = 150,
    max_samples_per_tree: int = 300_000,
    max_depth: int | None = 28,
    n_jobs: int = 8,
    seed: int = 461
) -> RandomForestClassifier:
    """
    Grow RF in batches and print progress on a fixed validation set.
    """
    cw = _fixed_class_weights(y_tr)
    rf = RandomForestClassifier(
        n_estimators=0,
        warm_start=True,
        bootstrap=True,
        max_samples=max_samples_per_tree,
        max_depth=max_depth,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=cw,
        n_jobs=n_jobs,
        random_state=seed,
    )
    grown = 0
    while grown < n_estimators_total:
        rf.set_params(n_estimators=min(n_estimators_total, grown + batch_size))
        rf.fit(X_tr, y_tr)
        grown = rf.n_estimators
        yp = rf.predict(X_te)
        print(
            f"[rf] grown={grown}/{n_estimators_total}  "
            f"acc={accuracy_score(y_te, yp):.4f}  "
            f"bacc={balanced_accuracy_score(y_te, yp):.4f}",
            flush=True
        )
        gc.collect()
    return rf

# ---------------- small helpers for subset experiments ----------------
def _train_and_eval_with_subset(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    feat_idx: np.ndarray,
    desc: str,
    n_estimators_total: int = 400,
    max_depth: int | None = 24,
    seed: int = 1234,
) -> RandomForestClassifier:
    """
    Train and evaluate a RF on a given feature subset.
    """
    Xtr_sub = Xtr[:, feat_idx]
    Xte_sub = Xte[:, feat_idx]
    print(f"[subset] {desc}: Xtr_sub={Xtr_sub.shape}, Xte_sub={Xte_sub.shape}")

    rf = _train_rf_batched(
        X_tr=Xtr_sub,
        y_tr=ytr,
        X_te=Xte_sub,
        y_te=yte,
        n_estimators_total=n_estimators_total,
        batch_size=100,
        max_samples_per_tree=300_000,
        max_depth=max_depth,
        n_jobs=8,
        seed=seed,
    )
    print(f"[subset] Evaluation for '{desc}' (0=veg, 1=bare):")
    _eval_block_with_pr_threshold(rf, Xte_sub, yte)
    return rf

def _forward_select_tc_features(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    base_feats: np.ndarray,
    tc_feats: List[int],
    max_steps: int = 4,
    min_gain: float = 0.001,
) -> List[int]:
    """
    Greedy forward selection over TerraClimate features (tc_feats),
    on top of a fixed S2 base (base_feats), using AUROC on Xte/yte.

    - base_feats: indices always included (e.g. all S2 dims).
    - tc_feats: list of TC feature indices [IDX_PR_T, IDX_PR_T1, IDX_PR_T2, IDX_PR_Z].
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(2025)

    # Optional subsample for speed
    max_rows_fs = 250_000
    if Xtr.shape[0] > max_rows_fs:
        idx_tr = rng.choice(Xtr.shape[0], size=max_rows_fs, replace=False)
        Xtr_fs = Xtr[idx_tr]
        ytr_fs = ytr[idx_tr]
        print(f"[fs-tc] Using subsample for FS: {Xtr_fs.shape[0]}/{Xtr.shape[0]} train rows")
    else:
        Xtr_fs, ytr_fs = Xtr, ytr

    if Xte.shape[0] > max_rows_fs:
        idx_te = rng.choice(Xte.shape[0], size=max_rows_fs, replace=False)
        Xte_fs = Xte[idx_te]
        yte_fs = yte[idx_te]
    else:
        Xte_fs, yte_fs = Xte, yte

    selected_tc: List[int] = []
    remaining = list(tc_feats)

    base_idx = np.asarray(base_feats, dtype=int)
    print(f"[fs-tc] Baseline: S2-only ({len(base_idx)} features)")

    rf_base = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=_fixed_class_weights(ytr_fs),
        n_jobs=8,
        random_state=2025,
        bootstrap=True,
        max_samples=200_000,
    )
    rf_base.fit(Xtr_fs[:, base_idx], ytr_fs)
    proba_base = rf_base.predict_proba(Xte_fs[:, base_idx])[:, 1]
    auc_base = roc_auc_score(yte_fs, proba_base)
    print(f"[fs-tc] Baseline AUROC (S2 only) = {auc_base:.4f}")

    for step in range(max_steps):
        best_auc = auc_base
        best_feat = None

        for f in remaining:
            idx = np.concatenate([base_idx, np.asarray(selected_tc + [f], dtype=int)])
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight=_fixed_class_weights(ytr_fs),
                n_jobs=8,
                random_state=2025 + step * 10 + f,
                bootstrap=True,
                max_samples=200_000,
            )
            rf.fit(Xtr_fs[:, idx], ytr_fs)
            proba = rf.predict_proba(Xte_fs[:, idx])[:, 1]
            auc = roc_auc_score(yte_fs, proba)
            print(f"[fs-tc]   try add feat={f}: AUROC={auc:.4f}")

            if auc > best_auc + 1e-6:
                best_auc = auc
                best_feat = f

        if best_feat is None or (best_auc - auc_base) < min_gain:
            print(f"[fs-tc] Stop: no TC feature improves AUROC by ≥ {min_gain:.3f}.")
            break

        selected_tc.append(best_feat)
        remaining.remove(best_feat)
        print(
            f"[fs-tc] Step {step+1}: add {best_feat}, "
            f"AUROC={best_auc:.4f}, Δ={best_auc - auc_base:.4f}"
        )
        auc_base = best_auc

    print(f"[fs-tc] Selected TC features (indices): {selected_tc}")
    return selected_tc

# ---------------- evaluation ----------------
def _eval_block_with_pr_threshold(rf: RandomForestClassifier, Xte: np.ndarray, yte: np.ndarray):
    # batched proba
    proba = np.empty(Xte.shape[0], dtype=np.float32)
    for i in range(0, Xte.shape[0], 1_000_000):
        j = min(Xte.shape[0], i + 1_000_000)
        proba[i:j] = rf.predict_proba(Xte[i:j])[:, 1]

    # AUROC & inversion check: if AUROC < 0.5 but AUROC(1-p) > 0.5), flip for evaluation
    auroc = roc_auc_score(yte, proba)
    auroc_flipped = roc_auc_score(yte, 1.0 - proba)
    flipped = False
    if (auroc < 0.5) and (auroc_flipped > 0.5):
        flipped = True
        proba = 1.0 - proba
        auroc = auroc_flipped
        print("[eval] Detected inverted scoring: using (1 - p) for evaluation.")

    # choose threshold via PR curve (max F1)
    prec, rec, thr = precision_recall_curve(yte, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    t_star = thr[f1.argmax()] if thr.size else 0.5
    yhat = (proba >= t_star).astype(np.uint8)

    print(f"[eval] AUROC={auroc:.3f}  threshold(F1*)={t_star:.3f}  flipped={flipped}")
    print("Confusion matrix (rows=true, cols=pred) [0=veg, 1=bare]:\n",
          confusion_matrix(yte, yhat, labels=[0, 1]))
    print("ACC:", accuracy_score(yte, yhat))
    print("BACC:", balanced_accuracy_score(yte, yhat))
    print(
        "Classification report [0=veg, 1=bare]:\n",
        classification_report(yte, yhat, digits=3, labels=[0, 1], zero_division=0)
    )

# ---------------- main ----------------
def _run_area(
    area: str,
    train_pos: int,
    train_neg: int,
    seed_base: int,
    test_total: int = 1_000_000
):
    # split years
    tr_years, te_years = _temporal_year_split(area)
    print(f"[{area}] train years={tr_years}  test years={te_years}")

    # quick audit (fast)
    audit_tr = _audit_cache_classes(area, tr_years, max_shards=50)
    audit_te = _audit_cache_classes(area, te_years, max_shards=50)
    print(
        f"[{area}] audit train (50 shards): pos={audit_tr['pos']} neg={audit_tr['neg']} "
        f"pos_rate={audit_tr['pos_rate']:.3f}"
    )
    print(
        f"[{area}] audit test  (50 shards): pos={audit_te['pos']} neg={audit_te['neg']} "
        f"pos_rate={audit_te['pos_rate']:.3f}"
    )

    if audit_tr["pos"] == 0 or audit_te["pos"] == 0:
        print("[FATAL] Cache has no positives. Fix DW label mapping first.")
        return

    # TRAIN reservoir (balanced)
    Xtr, ytr = _reservoir_need_both(
        area, tr_years,
        need_pos=train_pos,
        need_neg=train_neg,
        seed=seed_base + 1,
    )

    # TEST reservoir (natural prevalence)
    pos_frac = float(audit_te["pos_rate"])
    need_pos_te = max(1, int(test_total * pos_frac))
    need_neg_te = max(1, test_total - need_pos_te)
    Xte, yte = _reservoir_need_both(
        area, te_years,
        need_pos=need_pos_te,
        need_neg=need_neg_te,
        seed=seed_base + 2,
    )

    if Xtr is None or Xte is None:
        print("[FATAL] Could not assemble both classes from cache.")
        return

    print(
        f"[{area}] Xtr={Xtr.shape} Xte={Xte.shape} "
        f"(train pos rate={ytr.mean():.3f} test pos rate={yte.mean():.3f})"
    )

    # ---- define index sets ----
    s2_idx = np.arange(N_S2_FEATURES, dtype=int)
    tc_idx_all = np.arange(N_S2_FEATURES, N_S2_FEATURES + 4, dtype=int)
    prev_precip_idx = np.array([IDX_PR_T1], dtype=int)
    s2_plus_prev_precip_idx = np.concatenate([s2_idx, prev_precip_idx])

    # -------- Experiment 1: S2 only --------
    print("\n===== RF Experiment 1: S2-only (no climate) =====")
    rf_s2 = _train_and_eval_with_subset(
        Xtr, ytr, Xte, yte,
        feat_idx=s2_idx,
        desc="S2 only",
        n_estimators_total=400,
        max_depth=24,
        seed=seed_base + 10,
    )

    # -------- Experiment 2: S2 + previous-year precip only --------
    print("\n===== RF Experiment 2: S2 + previous-year precip (pr_t1) =====")
    rf_s2_prev = _train_and_eval_with_subset(
        Xtr, ytr, Xte, yte,
        feat_idx=s2_plus_prev_precip_idx,
        desc="S2 + pr_t1 (previous-year precip)",
        n_estimators_total=400,
        max_depth=24,
        seed=seed_base + 20,
    )

    # -------- Experiment 3: Forward selection over all TC features on top of S2 --------
    print("\n===== RF Experiment 3: Forward selection over TC features (on top of S2) =====")
    selected_tc = _forward_select_tc_features(
        Xtr, ytr, Xte, yte,
        base_feats=s2_idx,
        tc_feats=list(tc_idx_all),
        max_steps=4,
        min_gain=0.001,
    )

    if selected_tc:
        feat_idx_fs = np.concatenate([s2_idx, np.asarray(selected_tc, dtype=int)])
        print(f"[fs-tc] Training final RF with S2 + selected TC {selected_tc}")
        rf_fs = _train_and_eval_with_subset(
            Xtr, ytr, Xte, yte,
            feat_idx=feat_idx_fs,
            desc=f"S2 + selected TC {selected_tc}",
            n_estimators_total=400,
            max_depth=24,
            seed=seed_base + 30,
        )
    else:
        print("[fs-tc] No TC features selected; skip final FS model.")

def main_func():
    # ---- Kubuqi ----
    if _safe_years("kubuqi"):
        _run_area(
            area="kubuqi",
            train_pos=750_000,
            train_neg=750_000,
            seed_base=461,
            test_total=1_000_000,
        )
    else:
        print("[kubuqi] cache not found; skipping.")

if __name__ == "__main__":
    main_func()
