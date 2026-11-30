# Stage 1 — Exploratory Data Analysis & Preprocessing

Raw CPCB station-hour data → cleaned, causally gap-filled hourly series with the forecast target and splits.
Open **`01_EDA_and_Preprocessing.ipynb`** for the full walkthrough (every plot, table and decision).

**Task.** Forecast PM2.5 at exactly **t + 24 h** for CPCB station *s* at issue hour *t* (IST). Early-warning label:
**PM2.5 > 90 µg/m³** ("Poor or worse"). Every input must be available at *t*.

## Run

From the repository root (≈ 3 min, ~3 GB RAM):

```bash
python "1_preprocesssinng and EDA/scripts/run_all.py"
```

| Script | Does |
|---|---|
| `scripts/common.py` | Shared, importable functions: loading, QC rules, causal imputation, targets/splits (stage 2 re-uses them) |
| `scripts/01_clean.py` | Raw audit (frequency, duplicates, units), drops `AQI`/`AQI_Bucket`/Xylene, faulty-reading QC |
| `scripts/02_eda.py` | Stations, network growth, distributions, seasonality, diurnal cycle, autocorrelation, spatial correlation, target, class balance, outliers, QC examples |
| `scripts/03_missingness.py` | Missingness by pollutant/year/season/station, sensors that never existed, gap lengths, missingness vs pollution level |
| `scripts/04_imputation.py` | Masked-gap comparison of 5 strategies, chooses the causal chain per pollutant, applies it, adds targets and splits |
| `scripts/build_notebook.py` | Builds and executes the notebook from the saved results |
| `scripts/viz.py` | Shared chart style |

## Outputs

| Path | Contents |
|---|---|
| `data/hourly_clean.parquet` | complete station-hour grid (2,589,083 rows), QC'd, NaN = missing (git-ignored) |
| `data/qc_codes.parquet` | rule that removed each reading (0 = kept) (git-ignored) |
| `data/hourly_prepared.parquet` | clean + filled pollutants, fill source, `target_pm25_t24`, `target_poor_t24`, `split`, `usable` — **input to stage 2** (git-ignored) |
| `results/*.csv, *.json` | every table quoted in the notebook (QC summary, missingness, imputation evaluation, class balance, …) |
| `results/figures/*.png` | all figures |

## Key decisions

* **Leakage first.** `AQI` and `AQI_Bucket` are computed from the same-hour pollutants, so they are dropped at load. Every QC rule and every fill
  step uses only information available at *t*. This is proved by the truncation test in stage 2.
* **Faulty readings (causal rules R1–R6).** Negatives, 0.0 placeholders, CO unit faults (> 5× network for 30 days), night-peaking O3 analysers,
  stuck sensors (≥ 12 h identical), uncorroborated one-hour spikes, saturation without build-up. Genuine episodes are kept: outliers are
  flagged, never clipped.
* **Imputation.** On 3,000 realistic artificial gaps per pollutant (2019), forward fill for *k* h → same-city stations / 14-day same-hour
  profile → training median beats the alternatives. PM2.5 normalised MAE is 0.26, against 0.37 for forward fill, 0.47 for the old
  training-profile method, and 0.30 for linear interpolation, which is non-causal. Missingness flags are kept as features.
* **Splits by target time:** train 2015–18, validation 2019, test Jan–Jun 2020. The 33 test stations with no training rows are tracked for
  new-station evaluation.

## Headline facts

110 stations, 26 cities, hourly from 2015-01-01 to 2020-07-01. 1,922,563 usable rows (train 844,734 / val 681,091 / test 396,738).
The Poor share is 33% in train, 27% in validation and 17% in test (no post-monsoon months, plus the lockdown).
PM2.5 autocorrelation: 0.94 at 1 h, 0.71 at 24 h, 0.52 at 168 h. Same-city stations correlate at r ≈ 0.92.
