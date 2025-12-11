#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Structured EDA report aligned to YOUR RF pipeline.

Outputs
-------
<outdir>/report.md
<outdir>/tables/*.csv
<outdir>/plots/*.png   (if --make_plots)
<outdir>/meta.json     (sources + config)

Covers exactly:
- Description
- Data sources
- Data statistics on the data source size
- Preprocessing (fusion, imputation, transformation)
- Data statistics of the processed dataset (size, class balance, correlation matrices)
- Visualization & exploratory analysis (optional)

Fast defaults:
- Balanced reservoir 20k/20k
- No raster shape probing
- Pearson corr matrix capped to <=120 features
"""

from __future__ import annotations
import os, json, argparse, importlib, math, time
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----- import your local modules (package-relative) -----
from random_forest1.data_loader import load_classification_data, SEASONS
_trainer = importlib.import_module("random_forest1.trainer")

# trainer helpers present in your code
def _maybe(n): return getattr(_trainer, n, None)
_year_dirs           = _maybe("_year_dirs")
_audit_cache_classes = _maybe("_audit_cache_classes")
_reservoir_need_both = _maybe("_reservoir_need_both")

NAMES9 = ["B2","B3","B4","B8","B11","B12","NDVI","NDMI","NDBI"]
TC4    = ["pr_t","pr_t1","pr_t2","pr_z"]

# ----------------- utilities -----------------
def ensure_dir(p: str): os.makedirs(p, exist_ok=True)

def infer_layout(F: int, add_tc_hint: Optional[bool]=None) -> Tuple[int, bool]:
    T, has_tc = None, False
    if F % 9 == 0: T, has_tc = F // 9, False
    if (F >= 4) and (F - 4) % 9 == 0:
        T_tc = (F - 4) // 9
        if add_tc_hint is True or (add_tc_hint is None and T is None):
            T, has_tc = T_tc, True
    if T is None: raise ValueError(f"Cannot infer (T, has_tc) from F={F}")
    return T, has_tc

def feature_index_map(F: int, T: int, has_tc: bool) -> Dict[str, List[int]]:
    idx: Dict[str, List[int]] = {}
    for t in range(T):
        for j, nm in enumerate(NAMES9):
            idx[f"{nm}_S{t+1}"] = [t*9 + j]
    for nm in NAMES9:
        idx[nm] = [t*9 + NAMES9.index(nm) for t in range(T)]
    idx["S2_raw_all"] = [t*9 + j for t in range(T) for j in range(6)]
    idx["S2_idx_all"] = [t*9 + j for t in range(T) for j in range(6, 9)]
    if has_tc:
        base = 9*T
        for j, nm in enumerate(TC4):
            idx[nm] = [base + j]
        idx["TC_all"] = list(range(base, base+4))
        idx["ALL"] = list(range(9*T + 4))
    else:
        idx["ALL"] = list(range(9*T))
    return idx

def expand_channels(request: str, idx_map: Dict[str, List[int]], T: int) -> Tuple[List[int], List[str]]:
    req = [s.strip() for s in request.split(",") if s.strip()]
    cols, names, seen = [], [], set()
    for r in req:
        if r not in idx_map: raise ValueError(f"Unknown channel spec: {r}")
        for c in idx_map[r]:
            if c in seen: continue
            seen.add(c)
            if c < 9*T:
                t = c // 9; j = c % 9
                nm = f"{NAMES9[j]}_S{t+1}"
            else:
                nm = TC4[c - 9*T]
            cols.append(c); names.append(nm)
    return cols, names

def discover_years_from_cache(area: str) -> List[int]:
    if _year_dirs is None: return []
    return sorted(_year_dirs(area).keys())

def get_balanced_sample(area: str, add_tc: bool, force_rebuild: bool,
                        sample_cap_year: Optional[int],
                        need_pos: int, need_neg: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    # Trigger/refresh cache (no rebuild unless asked)
    try:
        _ = load_classification_data(area=area, add_tc=add_tc,
                                     force_rebuild=force_rebuild,
                                     sample_cap_per_year=sample_cap_year,
                                     build_only=True)
    except TypeError:
        _ = load_classification_data(area=area, add_tc=add_tc, force_rebuild=force_rebuild)

    years = discover_years_from_cache(area)
    if _reservoir_need_both is not None and years:
        Xb, yb = _reservoir_need_both(area, years, need_pos=need_pos, need_neg=need_neg, seed=seed)
        if Xb is not None: return Xb, yb

    # Fallback to arrays (train+test), then balance
    Xtr, Xte, ytr, yte = load_classification_data(area=area, add_tc=add_tc,
                                                  force_rebuild=False,
                                                  sample_cap_per_year=sample_cap_year)
    X = np.vstack([Xtr, Xte]); y = np.concatenate([ytr, yte])
    rng = np.random.default_rng(seed)
    pos = np.where(y==1)[0]; neg = np.where(y==0)[0]
    n = min(len(pos), len(neg), need_pos, need_neg)
    take = np.concatenate([rng.choice(pos, n, replace=False),
                           rng.choice(neg, n, replace=False)])
    rng.shuffle(take)
    return X[take], y[take]

def compute_basic_stats(y: np.ndarray) -> Dict[str, float]:
    n = len(y); pos = int(np.sum(y==1)); neg = n - pos
    return {"n": n, "pos": pos, "neg": neg, "pos_rate": pos/max(1,n)}

def corr_matrices(X: np.ndarray, y: np.ndarray, cols: List[int], names: List[str],
                  max_feats_pearson: int = 120) -> Tuple[pd.DataFrame, pd.Series]:
    # cap sample & feature count for a readable Pearson matrix
    rng = np.random.default_rng(461)
    n = len(y)
    idx = rng.choice(n, size=min(n, 20000), replace=False)
    Xsub = X[idx][:, cols].astype(np.float32)
    k = min(Xsub.shape[1], max_feats_pearson)
    pearson_df = pd.DataFrame(
        np.corrcoef(Xsub[:, :k].T),
        index=[names[i] for i in range(k)],
        columns=[names[i] for i in range(k)]
    )
    # point-biserial vs label
    r_vals = []
    from scipy.stats import pointbiserialr
    for j, nm in enumerate(names):
        x = X[:, cols[j]]; m = np.isfinite(x)
        if m.any():
            try: r, _ = pointbiserialr(y[m], x[m])
            except Exception: r = np.nan
        else:
            r = np.nan
        r_vals.append(r)
    r_series = pd.Series(r_vals, index=names, name="pointbiserial_r").sort_values(ascending=False)
    return pearson_df, r_series

def save_csv(df: pd.DataFrame, path: str):
    ensure_dir(os.path.dirname(path)); df.to_csv(path, index=True if df.index.name else False)

def class_balance_plot(y: np.ndarray, outpng: str):
    ensure_dir(os.path.dirname(outpng))
    import matplotlib.pyplot as plt
    plt.figure(figsize=(4.6,3.0))
    plt.bar(["neg(0)","pos(1)"], [int(np.sum(y==0)), int(np.sum(y==1))])
    plt.title("Class balance (processed/reservoir)"); plt.ylabel("count")
    plt.tight_layout(); plt.savefig(outpng, dpi=160); plt.close()

def barh_series(s: pd.Series, title: str, outpng: str, topk: int = 30):
    ensure_dir(os.path.dirname(outpng))
    d = s.dropna().sort_values(ascending=False).head(topk).iloc[::-1]
    plt.figure(figsize=(7.2, max(3.0, 0.26*len(d))))
    plt.barh(d.index, d.values)
    plt.title(title); plt.xlabel("value"); plt.tight_layout()
    plt.savefig(outpng, dpi=160); plt.close()

def histograms(X: np.ndarray, y: np.ndarray, cols: List[int], names: List[str],
               outdir: str, nsamples: int=30000, max_features: int=36, per_fig: int=12):
    ensure_dir(outdir)
    rng = np.random.default_rng(461)
    n = len(y); take = min(n, nsamples)
    idx = rng.choice(n, size=take, replace=False) if take < n else np.arange(n)
    Xs, ys = X[idx][:, cols], y[idx]
    k = min(Xs.shape[1], max_features)
    nfig = math.ceil(k / per_fig)
    for fi in range(nfig):
        s, e = fi*per_fig, min((fi+1)*per_fig, k)
        cols_this = e - s
        ncols = 3 if cols_this >= 9 else (2 if cols_this >= 4 else 1)
        nrows = math.ceil(cols_this / ncols)
        plt.figure(figsize=(ncols*4.0, nrows*3.0))
        for j in range(cols_this):
            ax = plt.subplot(nrows, ncols, j+1)
            xcol = Xs[:, s+j]; m = np.isfinite(xcol)
            ax.hist(xcol[m & (ys==0)], bins=50, alpha=0.6, label="0")
            ax.hist(xcol[m & (ys==1)], bins=50, alpha=0.6, label="1")
            ax.set_title(names[s+j], fontsize=8); ax.tick_params(labelsize=8)
        handles, _ = ax.get_legend_handles_labels()
        if handles: plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"hists_{fi+1:02d}.png"), dpi=140)
        plt.close()

# ----------------- main -----------------
def main():
    ap = argparse.ArgumentParser(description="Structured EDA report aligned to your RF code")
    ap.add_argument("--area", default="kubuqi", choices=["kubuqi","gobi"])
    ap.add_argument("--add_tc", action="store_true", help="include TerraClimate features (pr_t,pr_t1,pr_t2,pr_z)")
    ap.add_argument("--channels", default="S2_raw_all,S2_idx_all", help="channel groups or feature names, comma-separated; use 'ALL' for everything")
    ap.add_argument("--force_rebuild", action="store_true")
    ap.add_argument("--sample_cap_year", type=int, default=None)
    ap.add_argument("--reservoir_pos", type=int, default=20000)
    ap.add_argument("--reservoir_neg", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=461)

    # Narrative fields → report.md
    ap.add_argument("--data_description", default=f"Binary land-degradation proxy using seasonal Sentinel-2 composites ({len(SEASONS)} seasons) with optional TerraClimate fusion; features per season = 6 raw bands + 3 indices (NDVI/NDMI/NDBI).")
    ap.add_argument("--data_sources", default="Sentinel-2 seasonal mosaics (B2,B3,B4,B8,B11,B12 + NDVI/NDMI/NDBI); optional TerraClimate precipitation stack (year t, t-1, t-2 + z-normalized).")
    ap.add_argument("--preprocessing_text", default="Seasonal compositing; spectral indices; optional climate fusion aligned to S2 grid; tree models (RF) require no standardization; NaNs handled per-metric by masking.")
    ap.add_argument("--outdir", default="eda_report_rf")
    ap.add_argument("--pearson_cap", type=int, default=120, help="max #features in Pearson matrix")
    ap.add_argument("--make_plots", action="store_true", help="also create PNG figures")
    args = ap.parse_args()

    t0 = time.time()
    outdir = args.outdir
    tables = os.path.join(outdir, "tables")
    plots  = os.path.join(outdir, "plots")
    ensure_dir(outdir); ensure_dir(tables); ensure_dir(plots)

    # ---- meta ----
    meta = {
        "area": args.area,
        "seasons": SEASONS,
        "channels_request": args.channels,
        "add_tc": args.add_tc,
        "reservoir": {"pos": args.reservoir_pos, "neg": args.reservoir_neg},
        "sample_cap_year": args.sample_cap_year,
        "force_rebuild": args.force_rebuild,
        "seed": args.seed,
    }

    # ---- processed dataset (balanced reservoir) ----
    Xb, yb = get_balanced_sample(
        area=args.area,
        add_tc=args.add_tc,
        force_rebuild=args.force_rebuild,
        sample_cap_year=args.sample_cap_year,
        need_pos=args.reservoir_pos,
        need_neg=args.reservoir_neg,
        seed=args.seed
    )
    N, F = Xb.shape
    T, has_tc = infer_layout(F, add_tc_hint=args.add_tc)
    idx_map = feature_index_map(F, T, has_tc)
    cols, names = expand_channels(args.channels if args.channels else "ALL", idx_map, T)

    # ---- source size stats (from shards) ----
    years = discover_years_from_cache(args.area)
    src_stats = {}
    if _audit_cache_classes is not None and years:
        audit = _audit_cache_classes(args.area, years, max_shards=50)
        src_stats = {
            "years": years,
            "shards_seen": int(audit.get("shards_seen", 0)),
            "pos_raw": int(audit.get("pos", 0)),
            "neg_raw": int(audit.get("neg", 0)),
            "pos_rate_raw": float(audit.get("pos_rate", 0.0))
        }
    else:
        src_stats = {"years": years, "note": "cache audit helper not available"}

    # ---- processed stats ----
    basic = compute_basic_stats(yb)
    pd.DataFrame([{
        "n_samples": basic["n"],
        "n_features_total": F,
        "n_features_selected": len(cols),
        "seasons": T,
        "has_tc": has_tc,
        "pos": basic["pos"],
        "neg": basic["neg"],
        "pos_rate": basic["pos_rate"],
    }]).to_csv(os.path.join(tables, "processed_dataset_stats.csv"), index=False)

    pearson_df, r_series = corr_matrices(Xb, yb, cols, names, max_feats_pearson=args.pearson_cap)
    # save tables
    ensure_dir(tables)
    pearson_df.to_csv(os.path.join(tables, "pearson_feature_corr.csv"))
    r_series.to_frame().to_csv(os.path.join(tables, "pointbiserial_vs_label.csv"))

    # ---- plots (optional) ----
    if args.make_plots:
        class_balance_plot(yb, os.path.join(plots, "class_balance.png"))
        # Pearson heatmap (no seaborn)
        k = min(pearson_df.shape[0], pearson_df.shape[1])
        plt.figure(figsize=(min(14, 0.25*k + 2), min(10, 0.25*k + 2)))
        plt.pcolormesh(pearson_df.values, shading="auto")
        plt.colorbar(label="Pearson r")
        plt.title("Feature–Feature Pearson correlation (capped)")
        plt.xticks(np.arange(k)+0.5, pearson_df.columns[:k], rotation=90, fontsize=7)
        plt.yticks(np.arange(k)+0.5, pearson_df.index[:k], fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(plots, "pearson_corr_heatmap.png"), dpi=160); plt.close()

        barh_series(r_series, "Point-biserial correlation vs. label (Top-K)", os.path.join(plots, "pointbiserial_topk.png"), topk=30)
        histograms(Xb, yb, cols, names, os.path.join(plots, "hists"), nsamples=30000, max_features=36, per_fig=12)

    # ---- meta + markdown report ----
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"meta": meta, "source_stats": src_stats}, f, indent=2)

    md = []
    md.append("# Data")
    md.append("")
    md.append("## Description")
    md.append(args.data_description)
    md.append("")
    md.append("## Data sources")
    md.append(args.data_sources)
    md.append("")
    md.append("## Data statistics on the data source size")
    if src_stats:
        md.append(f"- Years in cache: `{src_stats.get('years','[]')}`")
        if "shards_seen" in src_stats:
            md.append(f"- Shards seen: **{src_stats['shards_seen']}**")
            md.append(f"- Raw positives: **{src_stats['pos_raw']}**, raw negatives: **{src_stats['neg_raw']}**, raw pos-rate: **{src_stats['pos_rate_raw']:.3f}**")
        else:
            md.append("- (Cache audit helper not available; raw source stats limited.)")
    md.append("")
    md.append("## Preprocessing (data fusion, imputation, transformation)")
    md.append(args.preprocessing_text)
    md.append("")
    md.append("## Data statistics of the processed dataset")
    md.append(f"- Samples (balanced reservoir): **{int(basic['n'])}**  "
              f"(pos={basic['pos']}, neg={basic['neg']}, pos-rate={basic['pos_rate']:.3f})")
    md.append(f"- Feature layout: **F={F}**, selected **{len(cols)}**, seasons **T={T}**, has_TC={has_tc}")
    md.append("")
    md.append("Tables:")
    md.append("- `tables/processed_dataset_stats.csv`")
    md.append("- `tables/pearson_feature_corr.csv`  *(capped to keep size manageable)*")
    md.append("- `tables/pointbiserial_vs_label.csv`")
    md.append("")
    md.append("## Visualization and explorative analysis")
    if args.make_plots:
        md.append("![Class balance](plots/class_balance.png)")
        md.append("")
        md.append("![Pearson correlation heatmap](plots/pearson_corr_heatmap.png)")
        md.append("")
        md.append("![Point-biserial top-K](plots/pointbiserial_topk.png)")
        md.append("")
        md.append("*(Additional capped histograms under `plots/hists/`)*")
    else:
        md.append("_Plots not generated. Run with `--make_plots` to include figures._")

    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(md))

    print(f"[eda-report-rf] done in {time.time()-t0:.1f}s → {outdir}/report.md")

if __name__ == "__main__":
    main()

