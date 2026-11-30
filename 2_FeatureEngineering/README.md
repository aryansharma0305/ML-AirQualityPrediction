# Stage 2 — Feature engineering, leakage audit and feature selection

Stage-1 hourly grid + ERA5 weather + NASA FIRMS fires + calendar → 110 causal candidate features → **80 selected features** in a
300k-row model-ready dataset. Open **`02_Feature_Engineering.ipynb`** for the full walkthrough.

## Run

Requires stage 1 outputs. From the repository root (≈ 10 min, ~6 GB RAM peak):

```bash
python 2_FeatureEngineering/scripts/run_all.py
```

| Script | Does |
|---|---|
| `scripts/features.py` | Pure feature functions: ERA5 alignment, FIRMS latency and upwind weighting, pollutant/neighbour/missingness/calendar features |
| `scripts/01_build_features.py` | Builds all 110 candidates on the full grid (1.92 M usable rows), then draws a proportional stratified sample of 300k rows |
| `scripts/02_leakage_audit.py` | Truncation test with positive controls, target-proxy check, forbidden-column check, timing check, leakage table |
| `scripts/03_select_features.py` | Protected set, redundancy pruning, permutation importance on 2019, validated cut-off (≥ 70), train-only scaling |
| `scripts/04_validation_design.py` | Records the spatial/temporal validation decision; adds `target_year` and `fold_city` (5 grouped leave-city-out folds) |
| `scripts/build_notebook.py` | Builds and executes the notebook |

## Outputs

| Path | Contents |
|---|---|
| `data/final_dataset.parquet` | **Model input for stage 3.** 299,977 rows: ids, `split`, `target_year`, `station_in_train`, `fold_city`, targets, lockdown context, `abl_tgt_*` ablation columns, 80 features (unscaled) |
| `data/final_dataset_scaled.parquet` | Same rows, features standardised with training statistics (for PCA) |
| `data/features_full.parquet` | All 1,922,563 usable rows × 110 candidates |
| `results/feature_dictionary.csv` | Every candidate: group, source, timing, description, importance, redundancy, selected flag, leakage verdict |
| `results/selection_manifest.json` | Ordered list of the 80 selected features, plus the validation numbers |
| `results/leakage_audit.csv`, `leakage_checks.json`, `leakage_truncation.csv` | Leakage audit table and the automated checks |
| `results/scaler.json` | Training means and standard deviations |
| `results/validation_design.json`, `city_folds.csv` | Validation scenarios and the cities in each fold |
| `results/figures/*.png` | Importance, selection curve, feature families |

The `data/*.parquet` files are git-ignored; regenerate them with the run command above.

## Feature groups (candidates → selected)

Pollutant history 48 → 36 · Meteorology 22 → 21 · Calendar (target hour) 13 → 10 · Fires 6 → 5 · Neighbour stations 5 → 3 · Missingness 14 → 3 ·
Station location 2 → 2.

None of these are features: station/city/state IDs (kept as keys), `AQI`/`AQI_Bucket` (target leakage), weather at the target hour
(`abl_tgt_*`, used only for ablation), and lockdown/COVID phase (constant in training).

## Leakage guarantees

* **Truncation test.** The entire pipeline (stage-1 QC and imputation plus all features) was re-run on raw data cut at 2019-11-10 23:00. All 110
  features are identical on 1.42 M rows, including the last 24 h. Deliberately leaky controls (next-hour value, centred window) are detected.
* No feature has |Spearman| ≥ 0.98 with the target. The maximum is 0.81, for current and smoothed PM2.5.
* ERA5 is used **at or before** the issue time, as a stand-in for observed weather. Fires count only after detection plus a 3 h delivery latency.

## Selection

There is a protected set of 15 physical drivers (wind, humidity, boundary layer, ventilation, temperature, rain, stagnation, hour/month cycles,
fires, current and neighbour PM2.5). On top of that: redundancy removal at |ρ| ≥ 0.98, then LightGBM permutation importance measured on 2019
validation rows. The cut-off is the smallest k ≥ 70 within 0.5% of the best validation MAE, which gives **k = 80**. Validation MAE is 28.2 µg/m³,
against 32.2 for persistence. The test set is never used.

## Validation design (fixed before any model is trained)

The primary scenario is **known stations, chronological** (fit 2015–18, tune 2019, test Jan–Jun 2020). Three further views:
* **New stations:** test rows with `station_in_train == False` (33 stations), reported separately.
* **New cities:** `fold_city`. For fold *k*, fit on train-period rows of the other folds and evaluate on 2019 rows of fold *k*. Delhi is its own fold.
* **Walk-forward:** `target_year`. Fit ≤ 2017 → 2018, then fit ≤ 2018 → 2019. This covers the Oct–Dec season that the 2020 test lacks.

`split`, `target_year`, `fold_city`, ids, `target_*`, `abl_tgt_*`, `is_lockdown` and `covid_phase` are never model inputs.

Why ERA5 and FIRMS over the alternatives (Sentinel-5P, MODIS, MERRA-2, NASA POWER, OpenAQ, IMD), and the licence and quality caveats of
every source, are in notebook §2.1–§2.2.
