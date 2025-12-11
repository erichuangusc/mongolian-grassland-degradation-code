# data_loader.py — windowed I/O, shard cache, robust DW mapping (1/9/10 bands)
# + lockable prob1 semantics, + build_only to skip finalize

import os, re, glob, json, math, time, hashlib, shutil, stat, errno
import numpy as np
import rasterio as rio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from sklearn.model_selection import train_test_split
from tqdm import tqdm

SEASONS = ["01-02","03-04","05-06","07-08","09-10","11-12"]

# ---------------------------
# Helpers
# ---------------------------
def _first_year(fn: str):
    m = re.search(r'(?<!\d)(19|20)\d{2}(?!\d)', os.path.basename(fn))
    return int(m.group(0)) if m else None

def _parse_s2_year_from_vrt(path: str) -> int | None:
    fn = os.path.basename(path)
    m = re.search(r'_(19|20)\d{2}_', fn)
    return int(m.group(0)[1:5]) if m else _first_year(fn)

def _season_mosaics(s2_dir: str, area: str, year: int) -> list[str]:
    paths: list[str] = []
    for p in SEASONS:
        cog = os.path.join(s2_dir, f"COG_{area}_{year}_{p}.tif")
        vrt = os.path.join(s2_dir, f"VRT_{area}_{year}_{p}.vrt")
        if os.path.exists(cog):
            paths.append(cog)
        elif os.path.exists(vrt):
            paths.append(vrt)
    return paths

def _dw_year_mosaic(dw_dir: str, dw_gt_dir: str, area: str, year: int) -> str | None:
    prefs = [
        os.path.join(dw_dir,     f"COG_DW_{area}_{year}.tif"),
        os.path.join(dw_dir,     f"DW_{area}_{year}.vrt"),
        os.path.join(dw_gt_dir,  f"COG_DW_{area}_{year}.tif"),
        os.path.join(dw_gt_dir,  f"DW_{area}_{year}.vrt"),
    ]
    for p in prefs:
        if os.path.exists(p):
            return p
    globs = [
        os.path.join(dw_dir,     f"*{area}*{year}*.vrt"),
        os.path.join(dw_dir,     f"*{area}*{year}*.tif"),
        os.path.join(dw_gt_dir,  f"*{area}*{year}*.vrt"),
        os.path.join(dw_gt_dir,  f"*{area}*{year}*.tif"),
    ]
    for g in globs:
        cand = sorted(glob.glob(g))
        if cand:
            return cand[0]
    return None

def _tc_year_raster(tc_dir: str, area: str, year: int) -> str | None:
    vrt = os.path.join(tc_dir, f"TC_{area}_{year}.vrt")
    if os.path.exists(vrt):
        return vrt
    gl = sorted(glob.glob(os.path.join(tc_dir, f"TC_precip_{area}_{year}*.tif")))
    return gl[0] if gl else None

def _build_features_from_season_stack(season_stack_6: np.ndarray) -> np.ndarray:
    """
    Input: (T,6,H,W) for S2 bands [B2,B3,B4,B8,B11,B12]
    Output: (F, Npix) with F = 9*T (6 raw + NDVI/NDMI/NDBI)
    """
    T, C, H, W = season_stack_6.shape
    assert C == 6
    B2  = season_stack_6[:, 0]; B3  = season_stack_6[:, 1]; B4  = season_stack_6[:, 2]
    B8  = season_stack_6[:, 3]; B11 = season_stack_6[:, 4]; B12 = season_stack_6[:, 5]
    eps = 1e-6
    NDVI = (B8 - B4)  / (B8 + B4  + eps)
    NDMI = (B8 - B11) / (B8 + B11 + eps)
    NDBI = (B11 - B8) / (B11 + B8 + eps)
    feat = np.stack([B2,B3,B4,B8,B11,B12, NDVI,NDMI,NDBI], axis=1)  # (T,9,H,W)
    return feat.reshape(T*9, -1)

# ---------------------------
# Cache utilities
# ---------------------------
def _hash_paths(paths: list[str]) -> str:
    h = hashlib.sha1()
    for p in sorted([pp for pp in paths if pp and os.path.exists(pp)]):
        st = os.stat(p)
        h.update(p.encode()); h.update(str(int(st.st_mtime)).encode()); h.update(str(st.st_size).encode())
    return h.hexdigest()

def _cache_root(area: str) -> str:
    os.makedirs("cache_rf", exist_ok=True)
    d = os.path.join("cache_rf", area)
    os.makedirs(d, exist_ok=True)
    return d

def _manifest_path(area: str) -> str:
    return os.path.join(_cache_root(area), "manifest.json")

def _write_npz_shard(area: str, year: int, shard_id: int, X: np.ndarray, y: np.ndarray):
    shard_dir = os.path.join(_cache_root(area), f"year_{year}")
    os.makedirs(shard_dir, exist_ok=True)
    fn = os.path.join(shard_dir, f"shard_{shard_id:04d}.npz")
    np.savez_compressed(fn, X=X.astype(np.float32, copy=False), y=y.astype(np.uint8, copy=False))
    return fn

def _iter_cached_npz(area: str, years: list[int]):
    for y in years:
        shard_dir = os.path.join(_cache_root(area), f"year_{y}")
        if not os.path.isdir(shard_dir):
            continue
        for fn in sorted(glob.glob(os.path.join(shard_dir, "shard_*.npz"))):
            with np.load(fn, mmap_mode="r") as data:
                yield y, data["X"], data["y"]

# ---------------------------
# DW layout detection & semantics
# ---------------------------
# DW classes & bands: label (top-1 class 0..8) + 9 class-prob bands (sum to 1). :contentReference[oaicite:1]{index=1}
def _infer_dw_mode(ds: rio.io.DatasetReader) -> tuple[str, dict]:
    """
    Returns ('label_prob10'|'probs9'|'label1'|'binary1'|'prob1'|'unknown', info)
    """
    count = int(getattr(ds, "count", 1))
    info = {"count": count, "dtype": ds.dtypes[0], "nodata": ds.nodata}
    if count >= 10:
        return "label_prob10", info
    if count == 9:
        return "probs9", info
    # count == 1 → inspect a small window
    w = min(512, ds.width); h = min(512, ds.height)
    arr = ds.read(1, window=Window(0, 0, w, h))
    if arr.dtype.kind in "iu":
        u = np.unique(arr)
        if set(u.tolist()) <= {0,1}: return "binary1", info
        if int(np.nanmax(u)) <= 8:   return "label1", info
        return "unknown", info
    mn = float(np.nanmin(arr)); mx = float(np.nanmax(arr))
    if 0.0 <= mn <= mx <= 1.0: return "prob1", info
    return "unknown", info

def _make_posneg_sets(target: str):
    # default: POS = bare (7), NEG = vegetation (1,2,4,5) — good for desert AOIs
    if target == "veg_vs_bare":
        return {1,2,4,5}, {7}
    return {7}, {1,2,4,5}

# ---------------------------
# Main: build (or reuse) cache and return arrays
# ---------------------------
def load_classification_data(
    area: str,
    step: int = 1024,
    max_cache_rows_per_shard: int = 250_000,
    min_conf: float = 0.60,     # keep for other modes if you want
    add_tc: bool = True,
    force_rebuild: bool = False,
    sample_cap_per_year: int | None = None,
    random_state: int = 42,
    target: str = "bare_vs_veg",
    build_only: bool = False,
    prob1_semantics_override: str | None = "bare_prob",  # as before
    prob1_thresh: float = 0.50,  # can ignore later if you want
    # NEW: thresholds in terms of P_bare
    bare_pos_thresh: float = 0.30,
    bare_neg_thresh: float = 1.0 / 9.0,
):
    """
    Builds shard cache under cache_rf/<area>/year_<Y>/shard_XXXX.npz (X, y).
    Use build_only=True OR env BUILD_CACHE_ONLY=1 to skip finalize (avoid OOM).
    """
    if area not in ("kubuqi", "gobi","east_mn"):
        raise ValueError("area must be 'kubuqi' or 'gobi'")

    root     = os.path.join("exports", area)
    s2_dir   = os.path.join(root, "s2")
    dw_dir   = os.path.join(root, "dw")
    dw_gtdir = os.path.join(root, "dw_ground_truth")
    tc_dir   = os.path.join(root, "tc")

    # Discover years from S2 filenames
    s2_vrts = sorted(glob.glob(os.path.join(s2_dir, f"VRT_{area}_*.vrt")))
    cogs    = sorted(glob.glob(os.path.join(s2_dir, f"COG_{area}_*.tif")))
    years = { _parse_s2_year_from_vrt(p) for p in (s2_vrts + cogs) if _parse_s2_year_from_vrt(p) is not None }
    years = sorted(years)
    if not years:
        raise RuntimeError(f"No S2 season mosaics found in {s2_dir}.")
    print(f"[loader] {area}: years={years}", flush=True)

    # Manifest fingerprint (rebuild only when inputs change)
    all_inputs = []
    for y in years:
        all_inputs.extend(_season_mosaics(s2_dir, area, y))
        all_inputs.append(_dw_year_mosaic(dw_dir, dw_gtdir, area, y+1) or "")
        if add_tc:
            for yy in (y, y-1, y-2):
                all_inputs.append(_tc_year_raster(tc_dir, area, yy) or "")
    fp = _hash_paths([p for p in all_inputs if p])

    manifest_path = _manifest_path(area)
    old = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            old = json.load(f)

    cache_up_to_date = (old.get("fingerprint") == fp) and (old.get("years") == years)
    if cache_up_to_date and not force_rebuild:
        print("[cache] Using existing shards (fingerprint match).", flush=True)
        # allow cache-only return shortcut here too
        if build_only or os.getenv("BUILD_CACHE_ONLY") == "1":
            print("[cache] build_only/ENV set → skipping finalize/concat.", flush=True)
            return None, None, None, None
        return _finalize_from_cache(area, years, random_state)

    print("[cache] Rebuilding shards...", flush=True)
    POS_SET, NEG_SET = _make_posneg_sets(target)

    # Rasterio Env expects GDAL_CACHEMAX in BYTES (not "512M"). :contentReference[oaicite:2]{index=2}
    with rio.Env(GDAL_NUM_THREADS="ALL_CPUS", GDAL_CACHEMAX=512_000_000):
        for y in tqdm(years, desc="Years", unit="yr"):
            season_paths = _season_mosaics(s2_dir, area, y)
            if not season_paths:
                print(f"[loader] {area} {y}: no season mosaics; skip.", flush=True)
                continue

            season_ds = [rio.open(p) for p in season_paths]
            master = season_ds[0]

            # Align seasons to master grid
            aligned_seasons = []
            for ds in season_ds:
                if (ds.crs == master.crs and ds.transform == master.transform
                        and ds.width == master.width and ds.height == master.height):
                    aligned_seasons.append(ds)
                else:
                    aligned_seasons.append(
                        WarpedVRT(ds, crs=master.crs, transform=master.transform,
                                  width=master.width, height=master.height,
                                  resampling=Resampling.nearest)
                    )

            # DW(t+1)
            y_next = y + 1
            dw_path = _dw_year_mosaic(dw_dir, dw_gtdir, area, y_next)
            if not dw_path:
                for ds in aligned_seasons: ds.close()
                print(f"[loader] {area} {y}: no DW {y_next}; skip.", flush=True)
                continue

            dw_src = rio.open(dw_path)
            if (dw_src.crs == master.crs and dw_src.transform == master.transform
                    and dw_src.width == master.width and dw_src.height == master.height):
                dw_ds = dw_src; close_dw_src = False
            else:
                dw_ds = WarpedVRT(dw_src, crs=master.crs, transform=master.transform,
                                  width=master.width, height=master.height,
                                  resampling=Resampling.nearest); close_dw_src = True

            # Detect DW layout once per year
            dw_mode, dw_info = _infer_dw_mode(dw_ds)
            print(f"[DW] {area} {y}: mode={dw_mode} count={dw_info['count']} dtype={dw_info['dtype']} nodata={dw_info['nodata']}", flush=True)

            # prob1 semantics: LOCK globally if override is set (prevents year-to-year label flip)
            prob1_semantics = None
            if dw_mode == "prob1":
                if prob1_semantics_override in ("bare_prob", "veg_prob"):
                    prob1_semantics = prob1_semantics_override
                    print(f"[DW] {area} {y}: prob1 semantics OVERRIDDEN → {prob1_semantics}", flush=True)
                else:
                    # (optional) fallback: tags/NDVI correlation inference
                    desc0 = (getattr(dw_ds, "descriptions", None) or [None])[0]
                    try:
                        tags0 = dw_ds.tags(1) or {}
                    except Exception:
                        tags0 = {}
                    tag_str = " ".join([str(desc0 or ""), *(f"{k}:{v}" for k,v in tags0.items())]).lower()
                    if any(k in tag_str for k in ["bare", "soil", "sand"]):
                        prob1_semantics = "bare_prob"
                    elif any(k in tag_str for k in ["tree", "grass", "crop", "veg"]):
                        prob1_semantics = "veg_prob"
                    else:
                        # quick NDVI correlation on a small window
                        W = min(512, master.width); H = min(512, master.height)
                        w0 = Window(0, 0, W, H)
                        try:
                            p = dw_ds.read(1, window=w0).astype(np.float32, copy=False)
                            sB = season_ds[0].read(indexes=[3,4], window=w0).astype(np.float32, copy=False)  # B4, B8
                            B4, B8 = sB[0], sB[1]
                            ndvi = (B8 - B4) / (B8 + B4 + 1e-6)
                            a = p.reshape(-1); b = ndvi.reshape(-1)
                            m = np.isfinite(a) & np.isfinite(b)
                            corr = np.corrcoef(a[m], b[m])[0,1] if np.any(m) else 0.0
                            prob1_semantics = "veg_prob" if corr >= 0 else "bare_prob"
                            print(f"[DW] {area} {y}: prob1 inferred semantics={prob1_semantics} (corr={corr:.3f})", flush=True)
                        except Exception:
                            prob1_semantics = "veg_prob"
                            print(f"[DW] {area} {y}: prob1 inference failed; defaulting to veg_prob", flush=True)

            # TerraClimate (optional)
            tc_paths = [ _tc_year_raster(tc_dir, area, yy) for yy in (y, y-1, y-2) ] if add_tc else [None,None,None]
            tc_datasets = []
            for p in tc_paths:
                if p:
                    src = rio.open(p)
                    if (src.crs == master.crs and src.transform == master.transform
                            and src.width == master.width and src.height == master.height):
                        tc_datasets.append(src)
                    else:
                        tc_datasets.append(WarpedVRT(src, crs=master.crs, transform=master.transform,
                                                     width=master.width, height=master.height,
                                                     resampling=Resampling.nearest))
                else:
                    tc_datasets.append(None)

            n_rows = math.ceil(master.height / step)
            shard_id = 0
            X_buf, y_buf = [], []
            rng = np.random.default_rng(random_state + y)

            try:
                for ridx in tqdm(range(0, master.height, step), desc=f"Tiles {y}", total=n_rows, leave=False):
                    for cidx in range(0, master.width, step):
                        h = min(step, master.height - ridx)
                        w = min(step, master.width  - cidx)
                        window = Window(cidx, ridx, w, h)

                        # seasons → features
                        ss = []
                        for ds in aligned_seasons:
                            arr = ds.read(indexes=[1,2,3,4,5,6], window=window).astype(np.float32, copy=False)
                            if arr.size == 0: 
                                continue
                            ss.append(arr[None, ...])
                        if not ss: continue
                        season_stack = np.concatenate(ss, axis=0)
                        X_s2 = _build_features_from_season_stack(season_stack).T
                        X_win = X_s2

                        # TC features (optional)
                        if add_tc and tc_datasets[0] is not None:
                            pr_t  = tc_datasets[0].read(1, window=window).reshape(-1).astype(np.float32, copy=False)
                            pr_t1 = tc_datasets[1].read(1, window=window).reshape(-1).astype(np.float32, copy=False) if tc_datasets[1] else np.zeros_like(pr_t)
                            pr_t2 = tc_datasets[2].read(1, window=window).reshape(-1).astype(np.float32, copy=False) if tc_datasets[2] else np.zeros_like(pr_t)
                            base = np.stack([pr_t1, pr_t2], axis=0)
                            base_mean = np.nanmean(base, axis=0)
                            base_std  = np.nanstd (base,  axis=0); base_std[base_std==0]=np.nan
                            pr_z = (pr_t - base_mean) / (base_std + 1e-6)
                            for a in (pr_t, pr_t1, pr_t2, pr_z): a[~np.isfinite(a)] = 0.0
                            X_tc = np.stack([pr_t, pr_t1, pr_t2, pr_z], axis=1)
                            X_win = np.concatenate([X_s2, X_tc], axis=1)

                        # ---------- DW → binary labels ----------
                        if dw_mode == "label_prob10":
                            lbl   = dw_ds.read(1, window=window).astype(np.int16)
                            probs = dw_ds.read(indexes=list(range(2, 11)), window=window).astype(np.float32)  # (9, H, W)
                            h2, w2 = lbl.shape
                        
                            flat_probs = probs.reshape(9, -1)
                            # DW class 7 is bare in the default scheme
                            bare_prob = flat_probs[7].reshape(h2, w2)
                        
                            # P_bare ≥ 0.30 → positive (bare)
                            pos_mask = (bare_prob >= bare_pos_thresh)
                        
                            # P_bare ≤ 1/9 → strong negative (non-bare)
                            neg_mask = (bare_prob <= bare_neg_thresh)

                        elif dw_mode == "probs9":
                            probs = dw_ds.read(indexes=list(range(1, 10)), window=window).astype(np.float32)  # (9, H, W)

                            # DW index 7 = bare; axis 0 is class
                            bare_prob = probs[7, :, :].astype(np.float32)
                        
                            pos_mask = (bare_prob >= bare_pos_thresh)
                            neg_mask = (bare_prob <= bare_neg_thresh)

                        elif dw_mode == "label1":
                            lbl = dw_ds.read(1, window=window).astype(np.int16)
                            pos_mask = np.isin(lbl, list(POS_SET))
                            neg_mask = np.isin(lbl, list(NEG_SET))

                        elif dw_mode == "binary1":
                            lbl = dw_ds.read(1, window=window).astype(np.uint8)
                            pos_mask = (lbl == 1); neg_mask = (lbl == 0)

                        elif dw_mode == "prob1":
                            p = dw_ds.read(1, window=window).astype(np.float32)  # assume bare_prob if that's how you exported

                            # P_bare ≥ 0.30 → positive
                            pos_mask = (p >= bare_pos_thresh)
                        
                            # P_bare ≤ 1/9 → negative
                            neg_mask = (p <= bare_neg_thresh)

                        else:
                            continue

                        keep_mask = (pos_mask | neg_mask)
                        if not np.any(keep_mask):
                            continue

                        yk = np.where(pos_mask, 1, 0).astype(np.uint8).reshape(-1)[keep_mask.reshape(-1)]
                        Xk = X_win[keep_mask.reshape(-1)]

                        # optional downsample per-year
                        if sample_cap_per_year is not None:
                            n_rows_est = math.ceil(master.height/step); n_cols_est = math.ceil(master.width/step)
                            prob_keep = max(1.0 * sample_cap_per_year / (1 + n_rows_est * n_cols_est * max(1, Xk.shape[0])), 1e-3)
                            mask = rng.random(Xk.shape[0]) < prob_keep
                            Xk, yk = Xk[mask], yk[mask]
                            if Xk.size == 0: continue

                        X_buf.append(Xk); y_buf.append(yk)

                        if sum(len(a) for a in y_buf) >= max_cache_rows_per_shard:
                            Xc = np.concatenate(X_buf, axis=0); yc = np.concatenate(y_buf, axis=0)
                            _write_npz_shard(area, y, shard_id, Xc, yc)
                            shard_id += 1
                            X_buf, y_buf = [], []

                if y_buf:
                    Xc = np.concatenate(X_buf, axis=0); yc = np.concatenate(y_buf, axis=0)
                    _write_npz_shard(area, y, shard_id, Xc, yc)

            finally:
                for ds in aligned_seasons: ds.close()
                if isinstance(dw_ds, WarpedVRT): dw_ds.close()
                if close_dw_src: dw_src.close()
                for td in tc_datasets:
                    if td is not None: td.close()

            year_dir = os.path.join(_cache_root(area), f"year_{y}")
            n_shards = len(glob.glob(os.path.join(year_dir, "shard_*.npz")))
            print(f"[cache] {area} {y}: wrote {n_shards} shard(s).", flush=True)

    with open(manifest_path, "w") as f:
        json.dump({"fingerprint": fp, "years": years, "time": time.time()}, f)

    # Skip finalize if requested (avoids OOM); trainer streams shards.
    if build_only or os.getenv("BUILD_CACHE_ONLY") == "1":
        print("[cache] build_only/ENV set → skipping finalize/concat.", flush=True)
        return None, None, None, None

    return _finalize_from_cache(area, years, random_state)

def _finalize_from_cache(area: str, years: list[int], random_state: int):
    """Assemble arrays from shards. For very large data, consider streaming in the trainer."""
    X_parts, y_parts, years_vec = [], [], []
    for y, X, yv in _iter_cached_npz(area, years):
        X_parts.append(np.array(X))
        y_parts.append(np.array(yv))
        years_vec.extend([y] * len(yv))
    if not X_parts:
        raise RuntimeError(f"[cache] empty for area={area}; build step produced nothing.")

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    years_arr = np.asarray(years_vec, dtype=np.int32)

    if np.any(years_arr == 2024) and np.any(years_arr <= 2023):
        tr = years_arr <= 2023; te = years_arr == 2024
        X_train, y_train = X_all[tr], y_all[tr]
        X_test,  y_test  = X_all[te], y_all[te]
        print(f"[loader] split -> train={X_train.shape[0]} / test={X_test.shape[0]}", flush=True)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.2, stratify=y_all, random_state=random_state
        )
        print(f"[loader] fallback random split.", flush=True)
    return X_train, X_test, y_train, y_test

# -------- NFS-safe clear_cache (handles .nfs* 'sillyrename' files) --------
def _rm_file_quiet(path: str) -> bool:
    try: os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
    except Exception: pass
    try:
        os.remove(path); return True
    except FileNotFoundError:
        return True
    except Exception:
        return False

def _rmtree_nfs_safe(root: str, max_retries: int = 10, sleep_s: float = 0.25) -> None:
    if not os.path.isdir(root): return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for fn in filenames:
            _rm_file_quiet(os.path.join(dirpath, fn))
        for dn in dirnames:
            dp = os.path.join(dirpath, dn)
            for _ in range(max_retries):
                try:
                    os.rmdir(dp); break
                except OSError as e:
                    if e.errno in (errno.ENOTEMPTY, errno.EBUSY):
                        for z in glob.glob(os.path.join(dp, '.nfs*')):
                            _rm_file_quiet(z)
                        time.sleep(sleep_s); continue
                    elif e.errno == errno.ENOENT:
                        break
                    else:
                        time.sleep(sleep_s); continue
    for _ in range(max_retries):
        try:
            os.rmdir(root); return
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EBUSY):
                for z in glob.glob(os.path.join(root, '.nfs*')):
                    _rm_file_quiet(z)
                time.sleep(sleep_s); continue
            elif e.errno == errno.ENOENT:
                return
            else:
                time.sleep(sleep_s); continue
    shutil.rmtree(root, ignore_errors=True)

def clear_cache(area: str):
    d = os.path.join("cache_rf", area)
    if os.path.isdir(d):
        print(f"[cache] clearing: {d}")
        _rmtree_nfs_safe(d)
        if os.path.isdir(d):
            time.sleep(0.5); _rmtree_nfs_safe(d)
        if os.path.isdir(d):
            raise RuntimeError(f"[cache] failed to remove {d}. Try again or run: rm -rf {d}")
        print(f"[cache] cleared: {d}")






    

    
    
   