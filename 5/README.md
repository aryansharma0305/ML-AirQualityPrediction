# Stage 5: prediction UI

Run from PowerShell in the repository root:

```powershell
& './5/run.ps1'
```

Open **http://localhost:8501**. Alternatively use `python -m streamlit run 5/app.py`. The launcher uses the project's existing Python 3.13 environment when present. To use another environment, install `5/requirements.txt` first.

## What works

- **Historical replay:** select city, station, an available 2020 issue date and hour. The backend runs the exported XGBoost model and predicts PM2.5 24 hours later. It then compares with the observed outcome. It does not display a precomputed prediction as though it were live inference.
- **New observation snapshot:** upload a single CSV row with measured and engineered features in raw units. The app validates the station, timestamp, missing values, finite values and selected physical ranges. It recreates location codes, known calendar cycles and the original frozen scaling before inference. Downloadable blank and historical-example templates are included.
- **Forecast weather:** fetch a seven-day Open-Meteo weather outlook at the selected station. Internet access is required only for this mode. Target-time weather is displayed as context, not injected into a model trained on issue-time weather.

## Input contract and limits

The output is hourly PM2.5 in micrograms per cubic metre at issue time plus 24 hours. The `>90` flag is a project threshold, not official AQI. Time is IST. The app supports the existing monitoring stations, not arbitrary locations. The historical replay uses held-out 2020 samples; some hours are absent because the source table was sampled.

A current forecast requires pollutant measurements and engineered history, including up to 168 hours of rolling data, as well as recent fire and weather features. Time and place alone do not supply these inputs. The upload interface accepts a prepared snapshot; it does not collect current CPCB/FIRMS data or calculate all historical features from a sensor stream. Missing fields fail explicitly. The historical example must not be relabeled as current data. Calendar `days_from_diwali` must refer to the target year; the app derives the Diwali window from it. `observed_through` must be at or before the issue time. Validation cannot establish that uploaded measurements have truthful provenance.

The original source-time limitations remain: delayed ERA5 reanalysis, look-ahead in sensor QC, and within-training seasonal profiles. Post-2020 predictions are unvalidated extrapolations. This prototype satisfies the project interaction workflow; it is not an operational warning service.

## Files and reproduction

`app.py` is the UI; `backend.py` implements the frozen feature contract and optional weather call. `artifacts/` contains the exported Booster JSON, schema, station metadata, replay rows, templates and verification record. `scripts/export_model.py` refits the saved XGBoost settings on 2015–2018 and verifies parity against every saved 2020 prediction. `tests/test_app.py` tests inference, rejection cases, weather parsing and Streamlit interaction. `scripts/build_latex_report.py` produces the root LaTeX source; compilation intermediates and QA images go under `support/`.

```powershell
python 5/scripts/export_model.py
python 5/tests/test_app.py
```

To rebuild the root report, run `./5/scripts/compile_report.ps1` with Tectonic installed. The editable `.tex` and final `.pdf` stay in the repository root; compilation logs stay in `5/support/report_build/`. The first compilation may download LaTeX packages.

Weather reference and attribution: [Open-Meteo forecast API](https://open-meteo.com/en/docs). App framework and test API: [Streamlit documentation](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest). External weather is fetched only when the user clicks the weather button. No upload or prediction is sent to an external service.
