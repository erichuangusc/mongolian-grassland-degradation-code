# Data

## Description
Binary land-degradation proxy using seasonal Sentinel-2 composites (6 seasons) with optional TerraClimate fusion; features per season = 6 raw bands + 3 indices (NDVI/NDMI/NDBI).

## Data sources
Sentinel-2 seasonal mosaics (B2,B3,B4,B8,B11,B12 + NDVI/NDMI/NDBI); optional TerraClimate precipitation stack (year t, t-1, t-2 + z-normalized).

## Data statistics on the data source size
- Years in cache: `[2022, 2023, 2024]`
- Shards seen: **50**
- Raw positives: **1924036**, raw negatives: **50925628**, raw pos-rate: **0.036**

## Preprocessing (data fusion, imputation, transformation)
Seasonal compositing; spectral indices; optional climate fusion aligned to S2 grid; tree models (RF) require no standardization; NaNs handled per-metric by masking.

## Data statistics of the processed dataset
- Samples (balanced reservoir): **40000**  (pos=20000, neg=20000, pos-rate=0.500)
- Feature layout: **F=54**, selected **54**, seasons **T=6**, has_TC=False

Tables:
- `tables/processed_dataset_stats.csv`
- `tables/pearson_feature_corr.csv`  *(capped to keep size manageable)*
- `tables/pointbiserial_vs_label.csv`

## Visualization and explorative analysis
![Class balance](plots/class_balance.png)

![Pearson correlation heatmap](plots/pearson_corr_heatmap.png)

![Point-biserial top-K](plots/pointbiserial_topk.png)

*(Additional capped histograms under `plots/hists/`)*