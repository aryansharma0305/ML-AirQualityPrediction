# Stage 5 — Forecast dashboard (UI)

A Streamlit app integrated with the pipeline. You choose a CPCB station and a date and hour, and the app shows the **PM2.5 forecast for the same
hour tomorrow**, its **CPCB category** and health message, the **probability of a "Poor or worse" hour** and an **early-warning decision**. It also
compares all seven trained models against persistence and observed reality.

## Run

```bash
./5/run.sh                 # Linux / macOS
./5/run.ps1                # Windows PowerShell
# or:  python -m streamlit run 5/app.py
```

Then open **http://localhost:8501**. The launcher builds `artifacts/replay.parquet` on first run (about 15 s).

Prerequisites:
* stages 2 and 3 have been run, so that `2_FeatureEngineering/data/` and `3_ModelAnalysis/data/models/` exist;
* the packages in `requirements.txt`. scikit-learn must be **1.9.1**, the version the models were saved with.

## What the app does

| Tab | Shows |
|---|---|
| **🔴 Live forecast** | Fetches the last 8 days live from public APIs and rebuilds the 80 inputs with the **same** stage-1/2 code. Forecasts **every hour of the next 24 h** with all models: headline forecast, category, peak, hours Poor or worse, early warning. Includes a chart, an hourly table, a CSV download, and the weather context. |
| **Forecast** | The chosen model's forecast and CPCB category with the health statement, P(Poor) from the direct classifier, and the alert decision (thresholds tuned on 2019). Then every model side by side (7 families + ensemble + persistence) against the observed value. |
| **Timeline** | Forecast against observed for 7–30 days around the date, for any models, over CPCB category bands. MAE, Poor hours caught and false alerts in the window. |
| **Why this forecast?** | SHAP waterfall: how each input (PM2.5 now, wind, boundary layer, fires, …) moved this forecast from the model's average, in µg/m³. |
| **What-if** | Sliders for PM2.5 now, wind, boundary-layer height, humidity, rain, fires and temperature. All models re-forecast, with linked inputs kept consistent. |
| **Map** | Every station reporting at that hour, coloured by forecast category (works offline). |
| **Model performance** | Stage-3 test tables and figures, stage-4 analyses, and this station's own error record per model. |
| **About** | Pipeline, how to read the screen, limitations. |

Every number is computed **live by the saved stage-3 models** from the stage-2 features of that station-hour; nothing is pre-rendered.
`scripts/export_app_data.py` checks that these models reproduce the stage-3 test predictions exactly (`artifacts/verification.json`: largest
difference 3 × 10⁻⁵ µg/m³).

## Live forecasting: sources and limits

| Input | Live source | Note |
|---|---|---|
| Pollutants (PM2.5, PM10, NO2, O3, CO, SO2) | Open-Meteo air-quality API = Copernicus **CAMS** model, no key | A **model estimate (~40 km grid), not the station sensor**. Optionally *anchor* it with the station's current measured PM2.5. |
| Weather | Open-Meteo forecast API, no key | Same variables, units and hour alignment as the ERA5 training data (`features.era5_transform`) |
| Fires | NASA FIRMS VIIRS NRT, **free MAP_KEY** (`FIRMS_MAP_KEY` env var or the text box) | Without a key, fire inputs are 0 (under-forecasts in crop-burning season) |
| Calendar | `holidays` package | Public holidays and Diwali, with the same conventions as training |
| NO, NOx, NH3, benzene, toluene | not available | Treated as missing, like stations without those sensors in training |

Gap filling and features come from the training code itself (`common.impute`, `features.build`), so live and training inputs are computed
identically. The trained models expect CPCB sensor readings, so live forecasts driven by CAMS are **indicative**. The live tab needs internet;
every other tab works offline.

## Data shown

All usable hours from **2019 to June 2020** (1.08 M station-hours, 107 stations). This is the validation and test period, which no model was trained on
(training ended in 2018). The observed value is displayed after the forecast, for checking. Stations with no training history are flagged
"New station".

## Tests

```bash
python 5/tests/test_app.py
```

The tests cover:
* CPCB category breakpoints;
* finite forecasts and probabilities;
* changing the observed target cannot change a forecast (no leakage);
* what-if consistency;
* SHAP contributions summing to the forecast;
* parity with stage 3, and that only held-out rows are used;
* every tab rendering without an exception, for a known station and for a new station with AdaBoost selected.

## Limitations

* This is a **replay of held-out data, not a live feed**. A live deployment would pipe current CPCB, weather and FIRMS data through the same
  stage-1/2 code (`common.py`, `features.py`).
* ERA5 stands in for real-time weather observations (see the stage-2 leakage audit).
* The models under-forecast the most extreme hours and add little over persistence at unseen stations and during the 2020 lockdown (stage 3/4).

**Project report:** `scripts/build_latex_report.py` writes `Air_Quality_Project_Report.tex` from the stage 1-4 result files, so every
number matches the pipeline. Build the PDF with `./5/scripts/compile_report.sh` (or `compile_report.ps1` on Windows), which needs pdflatex
and latexmk. Report figures are copied to `support/report_figs/`.
