# Stage 3: chronological model benchmark

Open `03_Model_Analysis.ipynb` for the explained metrics, PCA variance, baseline comparison, tuning choices, plots and interpretation.

| Location | Contents |
|---|---|
| `scripts/run_benchmark.py` | Reproducible tuning and evaluation. |
| `scripts/build_notebooks.py` | Rebuilds the three annotated notebooks. |
| `scripts/summarize_spatial.py` | Compares test errors for known and unseen stations. |
| `data/` | Per-model 2020 test predictions. Generated Parquet files are Git-ignored. |
| `results/` | Tuning choices, PCA variance, baseline and model metrics, run manifest. |

Models: Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost. Every model uses the same 70-feature input, target PM2.5 at `t+24`, training years 2015–18, validation year 2019 and test period January–June 2020. Persistence and a training-only station/month/hour seasonal median are baselines.

Each model is evaluated **with and without PCA**. PCA and scaling sit inside the cross-validation pipeline and are refit within each training fold. A separate full-training PCA fit reports components and explained variance. Parallel `RandomizedSearchCV` uses 2017 and 2018 rolling folds with a 24-clock-hour embargo and two sampled parameter settings per model/branch on 8,000 training rows. This is a bounded first pass; the resulting settings are not claimed to be globally optimal. The chosen estimator refits on the full 2015–18 training split, then scores 2019 and 2020 without using either period for tuning.

Regression metrics are MAE, RMSE, R², and MAE for the worst 5% and 1% of actual PM2.5. A `>90 µg/m³` threshold derives Poor alerts, reported with precision, recall, F1 and PR-AUC (continuous predicted PM2.5 as the score). This is one regression model with derived alerts; direct classifiers can be added in the next stage if that framing is chosen.

## Retrospective result

PCA retained 32 of 70 components, explaining 95.12% of variance in training features. Every tested tree/boosting family had higher 2020 PM2.5 MAE with PCA. XGBoost without PCA had the lowest test MAE, **22.04 µg/m³**, compared with **24.01** for correctly computed persistence and **38.98** for the seasonal median. Its derived Poor-alert F1 was **0.710** and PR-AUC was **0.768**. The full per-model metrics and tuning choices are in `results/benchmark_metrics.csv` and `results/tuning_results.csv`; no model is declared deployable.

The test contains 14,731 rows from 33 stations unseen during training. `results/spatial_generalization.csv` separates their errors from known stations. Lower unseen-station MAE alone does not prove stronger spatial generalization because their pollution distribution differs.

**Interpretation limit:** the input table still contains delayed ERA5 reanalysis, future-dependent QC and training-profile look-ahead. These are exploratory retrospective scores, not a defensible deployed forecast. Read stage 1's `REVIEW.md` before citing any metric.
The 70-feature screen was fitted on all 2015–18 rows before the inner 2017/2018 tuning folds. Thus inner CV scores can be optimistic; the separate 2019 and 2020 evaluations did not participate in feature selection. A final nested experiment should repeat feature selection within each tuning fold after the source rebuild.

Run from the repository root with Python 3.13 and `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `xgboost`, `lightgbm`, `catboost`, `matplotlib`, `seaborn`, `nbformat`, and `nbclient`:

```powershell
python '3_ModelAnalysis/scripts/run_benchmark.py'
python '3_ModelAnalysis/scripts/summarize_spatial.py'
python '3_ModelAnalysis/scripts/build_notebooks.py'
```


