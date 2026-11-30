# Predicting Air Quality — PM2.5 one day ahead

Forecast the PM2.5 concentration at a CPCB monitoring station **24 hours ahead**, and issue an early warning when the hour is likely to be
**"Poor" or worse (PM2.5 > 90 µg/m³)**. Built for Topic 6 ([problem statement](Topic6_Air_Quality_Prediction.pdf)).

* **Data:** CPCB station-hour pollutants (2015–2020, 110 stations, 26 cities), ERA5 weather, NASA FIRMS fires, an Indian holiday/Diwali calendar.
* **Rows:** 1.92 M usable station-hours. The models use a stratified sample of 299,977 rows with **80 features**, chosen from 110 causal candidates.
* **Splits:** train 2015–18, validation 2019, test Jan–Jun 2020, all by target time.

## The pipeline — one folder per stage

| Stage | Folder | Open | What it does |
|---|---|---|---|
| 1 | [`1_preprocesssinng and EDA/`](1_preprocesssinng%20and%20EDA/README.md) | `01_EDA_and_Preprocessing.ipynb` | Raw audit, causal faulty-reading QC, EDA, missingness analysis, comparison of 5 imputation methods, targets and splits |
| 2 | [`2_FeatureEngineering/`](2_FeatureEngineering/README.md) | `02_Feature_Engineering.ipynb` | 110 features from CPCB, ERA5, FIRMS and the calendar; leakage audit with a truncation test; selection of 80; validation design |
| 3 | [`3_ModelAnalysis/`](3_ModelAnalysis/README.md) | `03_Model_Analysis.ipynb` | PCA, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost: with and without PCA, regression and direct classification, baselines, scenarios |
| 4 | [`4_AdditionalAnalysis/`](4_AdditionalAnalysis/README.md) | `04_Additional_Analysis.ipynb` | Analyses A (ablation), E (error analysis), F (explainability), and C (efficiency) as a bonus, across all seven models |
| 5 | [`5/`](5/README.md) | `./5/run.sh` → http://localhost:8501 | Streamlit dashboard: **live forecasting**, replay forecast, CPCB category, alert, model comparison, SHAP explanation, what-if, map |

Each stage has `scripts/run_all.py` (or a launcher) that rebuilds it from the previous stage's outputs. Large generated files (`*/data/`,
`5/artifacts/*.parquet`) are git-ignored. Rebuild them in stage order:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python "1_preprocesssinng and EDA/scripts/run_all.py"     # ~3 min
python 2_FeatureEngineering/scripts/run_all.py            # ~10 min, ~6.5 GB RAM
python 3_ModelAnalysis/scripts/run_all.py                 # ~1.5 h
./5/run.sh                                                # builds the UI data on first run
```

## Results on the untouched 2020 test (no PCA)

| | MAE µg/m³ | R² | Alert F1 | PR-AUC |
|---|---|---|---|---|
| Persistence (tomorrow = today) | 23.52 | 0.49 | 0.68 | 0.72 |
| **Random Forest** | **21.55** | 0.62 | 0.71 | 0.77 |
| Gradient Boosting | 21.72 | 0.62 | 0.71 | 0.77 |
| LightGBM | 21.93 | 0.62 | 0.72 | 0.77 |
| CatBoost / XGBoost / Decision Tree | 22.31 / 22.40 / 22.78 | 0.57–0.61 | 0.69–0.71 | 0.74–0.77 |
| AdaBoost | 24.56 | 0.57 | 0.71 | 0.77 |

The alert F1 and PR-AUC columns are for alerts derived from each model's forecast; per-model figures are in the stage-3 README.

* **Forecasts:** 6 of 7 families beat persistence. AdaBoost over-forecasts.
* **PCA:** keeps 95 % of the variance with 42 components but makes every model worse.
* **Alerts:** every family beats persistence. A direct classifier is only marginally better than thresholding the forecast.
* **Where the skill is:** known stations and the winter season. Little or none at unseen stations and during the 2020 lockdown.
* **Generalisation:** every family beats persistence in the walk-forward years. Only Random Forest beats it in all five leave-city-out folds.
* **Main weakness:** forecasts are pulled towards the typical value. Clean air is over-forecast and the worst 1 % of hours are under-forecast.

## Leakage safeguards

* `AQI` and `AQI_Bucket` are dropped at load.
* Every cleaning rule, gap-fill step and feature uses only information available at the issue time. A truncation test re-runs the whole
  pipeline on data cut at a date and finds zero differences in all 110 features; deliberately leaky control columns are caught.
* ERA5 weather is used at or before the issue time, as a stand-in for observed weather. Target-time weather is used only for the ablation.
* Hyper-parameters, alert thresholds and feature selection are fitted on 2019. The 2020 test is used once.

## Other files

* `dataset/`: raw sources and metadata (see `DATASET_CREATION.md` and `dataset/README.md`).
* `archive/`: the earlier pipeline, kept read-only for reference.
* `HANDOFF.md`: project status and remaining work.
* **`Air_Quality_Project_Report.pdf`**: the full project report (24 pages). It is generated from the stage result files by
  `5/scripts/build_latex_report.py`; rebuild with `./5/scripts/compile_report.sh` (Linux/macOS) or `./5/scripts/compile_report.ps1` (Windows).
