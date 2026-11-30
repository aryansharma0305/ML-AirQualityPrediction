# Stage 3 — Model benchmarking

All prescribed techniques — **PCA, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost** — are run on the
same rows, splits, 80 features and target (PM2.5 at t + 24 h; alert label PM2.5 > 90 µg/m³). Each is run **with and without PCA**, and each as both a
**regressor** (alerts derived from the forecast) and a **direct classifier**. Two baselines are included: persistence and a seasonal median.
Open **`03_Model_Analysis.ipynb`** for the full comparison.

## Run

Requires stage 2 outputs. From the repository root (about 1.5 h; AdaBoost and sklearn Gradient Boosting take most of it):

```bash
python 3_ModelAnalysis/scripts/run_all.py
```

| Script | Does |
|---|---|
| `scripts/bench.py` | Shared code: data, metrics, evaluation subsets, model factories, grids, PCA pipeline |
| `scripts/01_baselines.py` | Persistence and seasonal-median baselines, as forecasts and as alert scores |
| `scripts/02_pca.py` | PCA on training rows: explained variance, components for 95 %, loadings |
| `scripts/03_tune.py` | Grid per family: fit on 2015–18, choose by MAE on 2019 → `results/best_params.json` |
| `scripts/04_benchmark.py` | 7 families × {no PCA, PCA} × {regressor, classifier}; thresholds tuned on 2019; timings, sizes, predictions, models |
| `scripts/05_scenarios.py` | Walk-forward (2018, 2019) and five leave-city-out folds, with persistence on the same rows |
| `scripts/06_figures.py` | Comparison figures and summary tables |
| `scripts/build_notebook.py` | Builds and executes the notebook |

## Protocol

* **Splits:** train = targets in 2015–18 (131,806 rows), validation = 2019 (106,271), test = Jan–Jun 2020 (61,900, used once).
* **Hyper-parameters** are chosen on validation MAE, and **alert thresholds** on validation F1. Models are fitted on training rows only.
* **PCA:** StandardScaler + PCA (95 % variance → 42 components), both fitted on training rows inside the pipeline.
* **Metrics:**
  * regression: MAE, RMSE, R², MAE on the top 5 % and top 1 % of hours, bias;
  * alerts: precision, recall, F1, PR-AUC, and recall of Very Poor (> 120) and Severe (> 250) hours;
  * subsets: known and new stations, and the 2020 pre-lockdown, lockdown and unlock phases.

## Results (2020 test, no PCA)

| Model | MAE | R² | Alert F1 (derived / direct) | PR-AUC (derived / direct) |
|---|---|---|---|---|
| Persistence | 23.52 | 0.49 | 0.677 | 0.718 |
| Seasonal median | 39.45 | 0.09 | 0.549 | 0.591 |
| Decision Tree | 22.78 | 0.57 | 0.691 / 0.699 | 0.741 / 0.744 |
| Random Forest | **21.55** | 0.62 | 0.714 / 0.714 | 0.773 / 0.776 |
| AdaBoost | 24.56 | 0.57 | 0.707 / 0.709 | 0.766 / 0.772 |
| Gradient Boosting | 21.72 | 0.62 | 0.711 / 0.713 | 0.772 / 0.776 |
| XGBoost | 22.40 | 0.61 | 0.708 / 0.713 | 0.768 / **0.782** |
| LightGBM | 21.93 | 0.62 | **0.715** / 0.713 | 0.772 / 0.780 |
| CatBoost | 22.31 | 0.61 | 0.710 / 0.713 | 0.770 / 0.780 |

* **Forecast accuracy:** 6 of 7 families beat persistence. AdaBoost over-forecasts (bias about +10 µg/m³) and does not.
* **PCA** keeps 95 % of the variance with 42 of 80 components, but makes every model worse (test MAE +0.2 to +2.7).
* **Alerts:** every family beats persistence. Derived and direct alerts are within 0.008 F1 of each other; the direct classifier has a slightly
  higher PR-AUC.
* **Where the skill is:** about 10 % better than persistence at known stations and in pre-lockdown winter. Little or none at new stations and
  during the lockdown.
* **Main weakness:** forecasts are pulled towards the typical value. Clean hours are over-forecast, and the worst 1 % of hours are
  under-forecast by about 160 µg/m³ on average.

## Outputs

| Path | Contents |
|---|---|
| `results/benchmark_metrics.csv` | Every model × PCA × framing × split × subset |
| `results/baseline_metrics.csv`, `scenario_metrics.csv` | Baselines; walk-forward and leave-city-out folds |
| `results/summary_*_test.csv`, `mae_by_subset_test.csv`, `skill_by_subset_test.csv` | Tables quoted in the notebook |
| `results/tuning_results.csv`, `best_params.json` | Every tuned setting and the chosen one |
| `results/efficiency.csv` | Fit time, prediction time per 1,000 rows, model size (input to analysis C) |
| `results/pca_summary.json`, `pca_loadings.csv` | PCA variance and loadings |
| `data/predictions/*.parquet` | Validation and test forecasts and probabilities for every model, PCA branch and baseline (git-ignored) |
| `data/models/*.joblib` | Regressor + classifier + thresholds per family, no PCA, for the UI (git-ignored) |
