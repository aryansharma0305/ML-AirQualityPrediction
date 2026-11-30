# Predicting Air Quality — tomorrow's air-quality class at CPCB stations

**Team RSI** · Vedant (BT2024268) · Aryan (BT2024212) · Shreyas (IMT2024045) · Heer (IMT2024031)

A **classification** task, built for Topic 6 ([problem statement](archive/Topic6_Air_Quality_Prediction.pdf)). For a CPCB monitoring station and an
issue hour *t*, predict for the hour **t + 24 h**:

1. **the early warning**: will it be **"Poor" or worse** (PM2.5 > 90 µg/m³)?
2. **the CPCB PM2.5 category**: Good, Satisfactory, Moderate, Poor, Very Poor or Severe.

* **Data:** CPCB station-hour pollutants (2015–2020, 110 stations, 26 cities), ERA5 weather, NASA FIRMS fires, an Indian holiday/Diwali calendar.
* **Rows:** 1.92 M usable station-hours. The models use a stratified sample of 299,977 rows with **80 features**, chosen from 110 causal candidates.
* **Splits:** train 2015–18, validation 2019 (tuning, thresholds, feature selection), test Jan–Jun 2020 (used once), all by target time.

## Reports

| File | What it is |
|---|---|
| **[`Air_Quality_Presentation_Report.pdf`](Air_Quality_Presentation_Report.pdf)** | 13-page summary for the presentation: methodology with the reason for each design choice, ablation study, visualisations, final results |
| **[`archive/Air_Quality_Project_Report.pdf`](archive/Air_Quality_Project_Report.pdf)** | Full technical report (38 pages): all EDA, cleaning, feature EDA and selection, leakage audit, every classification table and figure, analyses A, E, F and C |

Both are generated from the stage result files: `python 5/scripts/build_latex_report.py` and `python 5/scripts/build_presentation_report.py`,
then compile the `.tex` files (e.g. `tectonic -X compile Air_Quality_Presentation_Report.tex`, or `./5/scripts/compile_report.sh`).
The generators write the `.tex` files to the repository root; the committed sources of the full report are kept in `archive/`.

## The pipeline — one folder per stage

| Stage | Folder | Open | What it does |
|---|---|---|---|
| 1 | [`1_preprocesssinng and EDA/`](1_preprocesssinng%20and%20EDA/README.md) | `01_EDA_and_Preprocessing.ipynb` | Raw audit, causal faulty-reading QC, EDA, missingness analysis, comparison of 5 imputation methods, targets and splits |
| 2 | [`2_FeatureEngineering/`](2_FeatureEngineering/README.md) | `02_Feature_Engineering.ipynb` | 110 features from CPCB, ERA5, FIRMS and the calendar; leakage audit with a truncation test; selection of 80; validation design |
| 3 | [`3_ModelAnalysis/`](3_ModelAnalysis/README.md) | `03_Model_Analysis.ipynb` | PCA, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost as direct classifiers (binary and six-class), each with and without PCA, against persistence and seasonal baselines |
| 4 | [`4_AdditionalAnalysis/`](4_AdditionalAnalysis/README.md) | `04_Additional_Analysis.ipynb` | Analyses A (ablation), E (error analysis), F (explainability), and C (efficiency) as a bonus, across all seven classifiers (`scripts/1*_cls_*.py`) |
| 5 | [`5/`](5/README.md) | `./5/run.sh` → http://localhost:8501 | Streamlit dashboard: predicted CPCB category and its probabilities, P(Poor or worse) and the alert, all models side by side, SHAP explanation, what-if, map, **live prediction** |

Each stage has `scripts/run_all.py` (or a launcher) that rebuilds it from the previous stage's outputs. Large generated files (`*/data/`,
`5/artifacts/*.parquet`) are git-ignored. Rebuild them in stage order:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python "1_preprocesssinng and EDA/scripts/run_all.py"     # ~3 min
python 2_FeatureEngineering/scripts/run_all.py            # ~10 min, ~6.5 GB RAM
python 3_ModelAnalysis/scripts/run_all.py                 # ~1.5 h (binary classifiers, PCA, baselines)
python 3_ModelAnalysis/scripts/07_multiclass.py           # six-class classifiers, with and without PCA
python 5/scripts/train_ui_classifiers.py                  # only if you need just the UI's classifiers (no PCA)
./5/run.sh                                                # builds the UI data on first run
```

## Results on the untouched 2020 test (no PCA)

| Model | Early warning PR-AUC | F1 | Recall | Category accuracy | Macro-F1 | Quadratic kappa |
|---|---|---|---|---|---|---|
| Persistence (tomorrow = today) | 0.718 | 0.677 | 0.701 | 0.552 | 0.460 | 0.750 |
| **XGBoost** | **0.781** | 0.714 | 0.777 | 0.580 | 0.467 | 0.775 |
| LightGBM | 0.780 | 0.713 | 0.780 | 0.578 | 0.466 | 0.774 |
| **CatBoost** | 0.780 | 0.713 | 0.771 | **0.583** | **0.471** | **0.777** |
| Random Forest | 0.776 | 0.714 | 0.756 | 0.583 | 0.462 | 0.776 |
| Gradient Boosting | 0.776 | 0.713 | 0.758 | 0.571 | 0.470 | 0.773 |
| AdaBoost | 0.772 | 0.709 | 0.775 | 0.566 | 0.463 | 0.769 |
| Decision Tree | 0.744 | 0.699 | 0.769 | 0.561 | 0.438 | 0.755 |

Alert thresholds were chosen on 2019 (max F1) and applied unchanged to 2020. Accuracy alone is not used for the warning: "Poor or worse"
is a minority class (17 % of test hours).

* **Early warning:** every family beats persistence; about 97 % of Severe hours are flagged a day ahead.
* **Categories:** 91–92 % of predictions are within one category of the truth. The narrow Poor band (90–120 µg/m³) is the hardest class,
  which is why the warning uses its own binary classifier.
* **PCA:** keeps 95 % of the variance with 42 components but lowers both tasks' scores for every family.
* **Ablation:** pollution history is the most important feature family, then meteorology; the other families matter little on their own.
  Using all 110 candidates or only the top 40 changes little, so the 80-feature selection holds up.
* **Explainability:** wind, boundary-layer height, ventilation and rain lower the risk; fires and current PM2.5 raise it (87.5 % of physics
  sign checks pass).
* **Where it fails:** short monsoon spikes, episode onsets and hours near a category boundary, the same for every family; better weather
  inputs (a forecast for the target hour) would help most.

## Leakage safeguards

* `AQI` and `AQI_Bucket` are dropped at load.
* Every cleaning rule, gap-fill step and feature uses only information available at the issue time. A truncation test re-runs the whole
  pipeline on data cut at a date and finds zero differences in all 110 features; deliberately leaky control columns are caught.
* ERA5 weather is used at or before the issue time, as a stand-in for observed weather. Target-time weather is used only for the ablation.
* Hyper-parameters, alert thresholds and feature selection are fitted on 2019. The 2020 test is used once.

## Other files

* `dataset/`: raw sources and metadata (see `dataset/README.md`).
* `archive/`: the earlier pipeline (read-only), the full report with its LaTeX sources, and the problem statement.
