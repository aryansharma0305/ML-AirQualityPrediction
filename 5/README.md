# Stage 5 — Air-quality category dashboard (UI)

A Streamlit app integrated with the pipeline. The task is **classification**: you choose a CPCB station and a date and hour, and the app
predicts, for the same hour tomorrow, the **CPCB PM2.5 category** (Good, Satisfactory, Moderate, Poor, Very Poor, Severe) with the probability
of each category, the **probability of a "Poor or worse" hour** (PM2.5 > 90 µg/m³) and the **early-warning decision**. It compares all
seven trained classifier families against persistence and the observed category. No PM2.5 value is forecast.

## Run

```bash
./5/run.sh                 # Linux / macOS
./5/run.ps1                # Windows PowerShell
# or:  python -m streamlit run 5/app.py
```

Then open **http://localhost:8501**. The launcher builds `artifacts/replay.parquet` on first run (about 15 s).

Prerequisites:
* stage 2 has been run, so that `2_FeatureEngineering/data/` exists;
* the classifiers in `3_ModelAnalysis/data/models/`: `<Model>.joblib` (binary "Poor or worse" classifier + its 2019 threshold, from
  `04_benchmark.py`) and `<Model>_cat.joblib` (six-class category classifier, from `07_multiclass.py`). If you only need the UI,
  `python 5/scripts/train_ui_classifiers.py` trains just these (no PCA) and checks them against the committed stage-3 test metrics;
* the packages in `requirements.txt`. scikit-learn must be **1.9.1**, the version the models were saved with.

## What the app does

| Tab | Shows |
|---|---|
| **🔴 Live prediction** | Fetches the last 8 days live from public APIs and rebuilds the 80 inputs with the **same** stage-1/2 code. Predicts the category of **every hour of the next 24 h** with all models: headline category, worst category, hours flagged Poor or worse, early warning. Includes category and P(Poor) charts, an hourly table and a CSV download. |
| **Prediction** | The chosen model's predicted category with the health statement and the probability of each of the six categories; P(Poor or worse) from the binary classifier and the alert decision (threshold tuned on 2019). Then every model side by side (7 families + ensemble + persistence) against the observed category. |
| **Timeline** | Predicted vs observed category, and P(Poor or worse), for 7–30 days around the date. Category accuracy, within-one-category rate, Poor hours caught and false alerts in the window. |
| **Why this prediction?** | SHAP waterfall: how each input moved this model's P(Poor or worse) from its average (probability or log-odds units). |
| **What-if** | Sliders for PM2.5 now, wind, boundary-layer height, humidity, rain, fires and temperature. All classifiers re-predict, with linked inputs kept consistent. |
| **Map** | Every station reporting at that hour, coloured by predicted category, sized by P(Poor or worse) (works offline). |
| **Model performance** | Stage-3 classification tables (binary and six-class, with and without PCA), classification figures, and this station's own record per model. |
| **About** | Pipeline, how to read the screen, limitations. |

Every number is computed **live by the saved stage-3 classifiers** from the stage-2 features of that station-hour; nothing is pre-rendered.
`scripts/export_app_data.py` checks that these classifiers reproduce the stage-3 test metrics (`artifacts/verification.json`).

## Live prediction: sources and limits

| Input | Live source | Note |
|---|---|---|
| Pollutants (PM2.5, PM10, NO2, O3, CO, SO2) | Open-Meteo air-quality API = Copernicus **CAMS** model, no key | A **model estimate (~40 km grid), not the station sensor**. Optionally *anchor* it with the station's current measured PM2.5. |
| Weather | Open-Meteo forecast API, no key | Same variables, units and hour alignment as the ERA5 training data (`features.era5_transform`) |
| Fires | NASA FIRMS VIIRS NRT, **free MAP_KEY** (`FIRMS_MAP_KEY` env var or the text box) | Without a key, fire inputs are 0 (under-predicts in crop-burning season) |
| Calendar | `holidays` package | Public holidays and Diwali, with the same conventions as training |
| NO, NOx, NH3, benzene, toluene | not available | Treated as missing, like stations without those sensors in training |

Gap filling and features come from the training code itself (`common.impute`, `features.build`), so live and training inputs are computed
identically. The trained models expect CPCB sensor readings, so live predictions driven by CAMS are **indicative**. The live tab needs internet;
every other tab works offline.

## Data shown

All usable hours from **2019 to June 2020** (1.08 M station-hours, 107 stations). This is the validation and test period, which no model was trained on
(training ended in 2018). The observed category is displayed after the prediction, for checking. Stations with no training history are flagged
"New station".

## Tests

```bash
python 5/tests/test_app.py
```

The tests cover:
* CPCB category breakpoints;
* six class probabilities summing to one, P(Poor) in [0, 1], alerts following the 2019 thresholds;
* changing the observed target cannot change a prediction (no leakage);
* what-if consistency;
* SHAP contributions adding up to the classifier output;
* parity with the stage-3 test metrics, and that only held-out rows are used;
* every tab rendering without an exception, for a known station and for a new station with AdaBoost selected.

## Limitations

* This is a **replay of held-out data, not a live feed**. A live deployment would pipe current CPCB, weather and FIRMS data through the same
  stage-1/2 code (`common.py`, `features.py`).
* ERA5 stands in for real-time weather observations (see the stage-2 leakage audit).
* Hours near a category boundary (especially the narrow Poor band, 90–120 µg/m³) are the hardest to classify a day ahead; the margin over persistence is smallest at unseen stations and during the 2020 lockdown (stage 3/4).

**Project report:** `scripts/build_latex_report.py` writes `Air_Quality_Project_Report.tex` from the stage 1-4 result files, so every
number matches the pipeline. Build the PDF with `./5/scripts/compile_report.sh` (or `compile_report.ps1` on Windows), which needs pdflatex
and latexmk. Report figures are copied to `support/report_figs/`.
