#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare.py — build SatMAE temporal-RGB dataset (with TerraClimate precip)
for Kubuqi / Gobi / East Mongolia, using **forecasting** pairs:

    S2(y) + TC(y)  -->  DW(y+1)

This script:
- Reuses data_loader.py helpers (DW mode, file discovery).
- Tiles S2 season mosaics into chips (default 224x224).
- Builds a 2-class bare-vs-vegetation label per chip using a HIGH-CONFIDENCE rule
  when DW is stored as bare probability (prob1):
    * confident bare      : P_bare >= 0.30
    * confident non-bare  : P_bare <= 1/9
    * keep tile only if:
        - ≥50% pixels are confident (bare or non-bare), and
        - the majority class among confident pixels is ≥60% of confident pixels.
- Saves per-chip temporal RGB frames + one extra frame encoding yearly precip.
- Writes fMoW-temporal-style CSV files that SatMAE's main_finetune.py can read.

Expected layout on CARC:
  landcover/
    exports/
      kubuqi/
        s2/
        dw/
        dw_ground_truth/
        tc/
    satmae/
      SatMAE/
        prepare.py
        data_loader.py

Run from SatMAE/:
  python3 prepare.py --area kubuqi
"""

import os
import math
import argparse
import csv
from typing import List

import numpy as np
import rasterio as rio
from rasterio.windows import Window
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
import imageio.v2 as imageio

from data_loader import (
    _season_mosaics,
    _dw_year_mosaic,
    _tc_year_raster,
    _make_posneg_sets,
    _parse_s2_year_from_vrt,
    _infer_dw_mode,
)

# thresholds for prob1/prob10/probs9, in terms of P_bare
BARE_POS_THRESH = 0.30
BARE_NEG_THRESH = 1.0 / 9.0

# tile-level confidence rules
MIN_CONF_FRACTION = 0.50   # ≥50% pixels confident
MAJORITY_FRACTION = 0.60   # majority ≥60% of confident pixels


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def discover_years(s2_dir: str, area: str) -> List[int]:
    """Discover available S2 years, mirroring load_classification_data logic."""
    import glob

    vrts = sorted(glob.glob(os.path.join(s2_dir, f"VRT_{area}_*.vrt")))
    cogs = sorted(glob.glob(os.path.join(s2_dir, f"COG_{area}_*.tif")))

    years = {
        _parse_s2_year_from_vrt(p)
        for p in (vrts + cogs)
        if _parse_s2_year_from_vrt(p) is not None
    }
    years = sorted(years)
    if not years:
        raise RuntimeError(f"No S2 season mosaics found in {s2_dir}.")
    print(f"[prepare] {area}: years={years}")
    return years


def normalize_3ch(arr: np.ndarray) -> np.ndarray:
    """Normalize a (3,H,W) float32 stack to uint8 RGB using robust percentiles."""
    assert arr.ndim == 3 and arr.shape[0] == 3, f"Expected (3,H,W), got {arr.shape}"
    mn = float(np.nanpercentile(arr, 2))
    mx = float(np.nanpercentile(arr, 98))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        mn = float(np.nanmin(arr))
        mx = float(np.nanmax(arr) + 1e-6)
    x = np.clip((arr - mn) / (mx - mn + 1e-6), 0.0, 1.0)
    rgb = (255.0 * x).astype(np.uint8).transpose(1, 2, 0)  # (H,W,3)
    return rgb


def tc_to_rgb(tc_arr: np.ndarray) -> np.ndarray:
    """Encode a single-band precipitation tile (H,W) as grayscale RGB (H,W,3)."""
    assert tc_arr.ndim == 2, f"Expected (H,W), got {tc_arr.shape}"
    mn = float(np.nanpercentile(tc_arr, 2))
    mx = float(np.nanpercentile(tc_arr, 98))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        mn = float(np.nanmin(tc_arr))
        mx = float(np.nanmax(tc_arr) + 1e-6)
    x = np.clip((tc_arr - mn) / (mx - mn + 1e-6), 0.0, 1.0)
    rgb = np.stack([x, x, x], axis=0)  # (3,H,W)
    return (255.0 * rgb).astype(np.uint8).transpose(1, 2, 0)


# ---------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------
def build_temporal_dataset(
    area: str,
    chip: int = 224,
    stride: int = 224,
    min_conf: float = 0.60,     # used for multi-class DW modes only
    prob1_thresh: float = 0.50, # kept for API symmetry; not used in prob1 mode
) -> None:
    """
    Build temporal RGB (+precip) dataset for a given area ("kubuqi", "gobi", "east_mn").

    DW logic:
      - detect layout with _infer_dw_mode
      - label_prob10 / probs9: use bare prob (class 7) with BARE_POS/NEG_THRESH
      - label1: direct class codes
      - binary1: 0/1 → neg/pos
      - prob1: HIGH-CONFIDENCE bare_prob rule with BARE_POS/NEG_THRESH and
        tile-level MIN_CONF_FRACTION + MAJORITY_FRACTION.
    """
    if area not in ("kubuqi", "gobi", "east_mn"):
        raise ValueError("area must be 'kubuqi', 'gobi', or 'east_mn'")

    # This file lives at: landcover/satmae/SatMAE/prepare.py
    here = os.path.dirname(os.path.abspath(__file__))

    # Absolute path to exports root: landcover/exports/
    exports_root = os.path.abspath(os.path.join(here, "..", "..", "exports"))

    root     = os.path.join(exports_root, area)
    s2_dir   = os.path.join(root, "s2")
    dw_dir   = os.path.join(root, "dw")
    dw_gtdir = os.path.join(root, "dw_ground_truth")
    tc_dir   = os.path.join(root, "tc")

    print(f"[prepare] using exports root: {exports_root}")
    print(f"[prepare] S2 dir: {s2_dir}")

    # Output root inside SatMAE/ — use *_hc suffix for high-confidence dataset
    data_root = os.path.join(here, "data")
    out_root  = os.path.join(data_root, f"{area}_temporal_tc_hc")
    fmow_root = os.path.join(out_root, "fmow")
    os.makedirs(fmow_root, exist_ok=True)

    # POS = bare (7), NEG = vegetation (1,2,4,5) — for multi-class DW modes
    POS_SET, NEG_SET = _make_posneg_sets("bare_vs_veg")

    years = discover_years(s2_dir, area)

    train_rows: List[List[object]] = []
    val_rows:   List[List[object]] = []

    for y in years:
        # FORECASTING: use S2/TC year y to predict DW year y+1
        # RF-style split: <=2023 train, 2024 val (2024→2025)
        split = "train" if y <= 2023 else ("val" if y == 2024 else "train")

        season_paths = _season_mosaics(s2_dir, area, y)
        if not season_paths:
            print(f"[prepare] {area} {y}: no season mosaics; skip.")
            continue

        season_ds = [rio.open(p) for p in season_paths]
        master = season_ds[0]
        print(
            f"[prepare] {area} {y}: seasons={len(season_ds)} "
            f"size={master.width}x{master.height}"
        )

        # Dynamic World labels for year+1: S2(y) → DW(y+1)
        dw_year = y + 1
        dw_path = _dw_year_mosaic(dw_dir, dw_gtdir, area, dw_year)
        if not dw_path:
            print(f"[prepare] {area} {y}: no DW for year+1 ({dw_year}); skip.")
            for ds in season_ds:
                ds.close()
            continue

        dw_src = rio.open(dw_path)
        if (
            dw_src.crs == master.crs
            and dw_src.transform == master.transform
            and dw_src.width == master.width
            and dw_src.height == master.height
        ):
            dw_ds = dw_src
            close_dw = False
        else:
            dw_ds = WarpedVRT(
                dw_src,
                crs=master.crs,
                transform=master.transform,
                width=master.width,
                height=master.height,
                resampling=Resampling.nearest,
            )
            close_dw = True

        dw_mode, dw_info = _infer_dw_mode(dw_ds)
        print(f"[prepare] {area} {y}: DW mode={dw_mode}, info={dw_info}")

        # TerraClimate precip for this year (optional extra frame)
        tc_path = _tc_year_raster(tc_dir, area, y)
        tc_ds = None
        tc_src = None
        close_tc = False
        if tc_path and os.path.exists(tc_path):
            tc_src = rio.open(tc_path)
            if (
                tc_src.crs == master.crs
                and tc_src.transform == master.transform
                and tc_src.width == master.width
                and tc_src.height == master.height
            ):
                tc_ds = tc_src
            else:
                tc_ds = WarpedVRT(
                    tc_src,
                    crs=master.crs,
                    transform=master.transform,
                    width=master.width,
                    height=master.height,
                    resampling=Resampling.nearest,
                )
                close_tc = True

        # tiling
        n_rows = math.ceil(master.height / stride)
        print(
            f"[prepare] {area} {y}: tiling with chip={chip}, stride={stride}, "
            f"rows={n_rows}"
        )

        total_px = chip * chip

        for r0 in range(0, master.height, stride):
            if r0 + chip > master.height:
                continue
            for c0 in range(0, master.width, stride):
                if c0 + chip > master.width:
                    continue

                win = Window(c0, r0, chip, chip)

                # -------- DW window → per-pixel POS/NEG masks --------
                if dw_mode == "label_prob10":
                    lbl   = dw_ds.read(1, window=win).astype(np.int16)
                    probs = dw_ds.read(
                        indexes=list(range(2, 11)), window=win
                    ).astype(np.float32)  # (9,H,W)

                    h2, w2 = lbl.shape
                    flat_probs = probs.reshape(9, -1)
                    bare_prob  = flat_probs[7].reshape(h2, w2)  # class 7 = bare

                    pos_mask = (bare_prob >= BARE_POS_THRESH)
                    neg_mask = (bare_prob <= BARE_NEG_THRESH)

                elif dw_mode == "probs9":
                    probs = dw_ds.read(
                        indexes=list(range(1, 10)), window=win
                    ).astype(np.float32)  # (9,H,W)
                    bare_prob = probs[7, :, :]  # class index 7 = bare
                    pos_mask  = (bare_prob >= BARE_POS_THRESH)
                    neg_mask  = (bare_prob <= BARE_NEG_THRESH)

                elif dw_mode == "label1":
                    lbl = dw_ds.read(1, window=win).astype(np.int16)
                    pos_mask = np.isin(lbl, list(POS_SET))
                    neg_mask = np.isin(lbl, list(NEG_SET))

                elif dw_mode == "binary1":
                    lbl = dw_ds.read(1, window=win).astype(np.uint8)
                    pos_mask = (lbl == 1)
                    neg_mask = (lbl == 0)

                elif dw_mode == "prob1":
                    p = dw_ds.read(1, window=win).astype(np.float32)
                    pos_mask = (p >= BARE_POS_THRESH)
                    neg_mask = (p <= BARE_NEG_THRESH)

                else:
                    # unknown DW layout; skip tile
                    continue

                # tile-level high-confidence rule
                pos_pixels  = int(pos_mask.sum())
                neg_pixels  = int(neg_mask.sum())
                conf_pixels = pos_pixels + neg_pixels

                if conf_pixels == 0:
                    continue

                frac_conf = conf_pixels / float(total_px)
                if frac_conf < MIN_CONF_FRACTION:
                    continue

                majority = max(pos_pixels, neg_pixels) / float(conf_pixels)
                if majority < MAJORITY_FRACTION:
                    continue

                # 1 = bare, 0 = veg
                ytile = 1 if pos_pixels >= neg_pixels else 0
                cls_name = "bare" if ytile == 1 else "veg"

                # -------- Build temporal RGB frames from S2 seasons --------
                frames: List[np.ndarray] = []
                for ds in season_ds:
                    # Assume first 6 bands ordered as [B2,B3,B4,B8,B11,B12];
                    # pick B4,B3,B2 → indexes [3,2,1] for RGB.
                    arr = ds.read(indexes=[3, 2, 1], window=win).astype(np.float32)
                    if arr.size == 0:
                        frames = []
                        break
                    frames.append(arr)

                if not frames:
                    continue

                tile_id  = f"{area}_Y{y}_R{r0}_C{c0}"
                tile_dir = os.path.join(fmow_root, split, cls_name, tile_id)
                os.makedirs(tile_dir, exist_ok=True)

                # save S2 RGB frames: t0..t{N-1}.png
                for t_idx, arr in enumerate(frames):
                    rgb = normalize_3ch(arr)
                    out_path = os.path.join(tile_dir, f"t{t_idx}.png")
                    imageio.imwrite(out_path, rgb)

                # save TerraClimate precip frame as extra time step: t{len(frames)}.png
                if tc_ds is not None:
                    tc_arr = tc_ds.read(1, window=win).astype(np.float32)
                    if np.isfinite(tc_arr).any():
                        tc_rgb = tc_to_rgb(tc_arr)
                        out_path_tc = os.path.join(tile_dir, f"t{len(frames)}.png")
                        imageio.imwrite(out_path_tc, tc_rgb)

                # CSV row uses path **relative to SatMAE root** (fmow/...)
                rel_path = os.path.join("fmow", split, cls_name, tile_id)
                row = [rel_path, ytile, y]  # y = input year

                if split == "train":
                    train_rows.append(row)
                else:
                    val_rows.append(row)

        # Close datasets
        for ds in season_ds:
            ds.close()
        if close_dw:
            dw_ds.close()
        dw_src.close()
        if tc_ds is not None:
            if close_tc and tc_ds is not tc_src:
                tc_ds.close()
            if tc_src is not None:
                tc_src.close()

    # Write CSVs SatMAE expects: path,label,year
    os.makedirs(out_root, exist_ok=True)
    train_csv = os.path.join(out_root, "train_2classes.csv")
    val_csv   = os.path.join(out_root, "val_2classes.csv")

    with open(train_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "year"])
        w.writerows(train_rows)
    print(f"[prepare] wrote {train_csv} ({len(train_rows)} rows)")

    with open(val_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "year"])
        w.writerows(val_rows)
    print(f"[prepare] wrote {val_csv} ({len(val_rows)} rows)")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build SatMAE temporal RGB (+TC) HIGH-CONFIDENCE forecasting dataset."
    )
    p.add_argument(
        "--area",
        type=str,
        default="kubuqi",
        choices=["kubuqi", "gobi", "east_mn"],
        help="Area name; must match subfolder under exports/.",
    )
    p.add_argument("--chip", type=int, default=224, help="Chip size (pixels).")
    p.add_argument("--stride", type=int, default=224, help="Stride between chips.")
    p.add_argument(
        "--min-conf",
        type=float,
        default=0.60,
        help="Min top1 prob for multi-class DW labels (non-prob1 modes).",
    )
    p.add_argument(
        "--prob1-thresh",
        type=float,
        default=0.50,
        help="Unused in prob1 mode; kept for API symmetry.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_temporal_dataset(
        area=args.area,
        chip=args.chip,
        stride=args.stride,
        min_conf=args.min_conf,
        prob1_thresh=args.prob1_thresh,
    )

