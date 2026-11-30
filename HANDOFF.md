# Handoff: Air-quality project state (30 Nov 2026)

Read this first when resuming on a new machine. It covers what is done, what is left, how to set up, and the decisions that must not be
reversed. Problem statement: `Topic6_Air_Quality_Prediction.pdf` (root).

**Task.** Forecast PM2.5 at **t + 24 h** for CPCB station *s* at issue hour *t* (IST). The alert label is **PM2.5 > 90 µg/m³** ("Poor or
worse"). Every input must be available at *t*.

---

## 1. Status by stage

| Stage | Folder | Status | Entry point |
|---|---|---|---|
| 1 EDA & preprocessing | `1_preprocesssinng and EDA/` | ✅ Done; notebook executed | `scripts/run_all.py` (~3 min) |
| 2 Features, leakage audit, selection | `2_FeatureEngineering/` | ✅ Done; notebook executed | `scripts/run_all.py` (~10 min, ~6.5 GB RAM peak) |
| 3 Model benchmarking | `3_ModelAnalysis/` | ✅ Done; notebook executed | `scripts/run_all.py` (~1.5 h) |
| 4 Additional analyses | `4_AdditionalAnalysis/` | ✅ Done: A, E, F (+ C bonus); notebook executed | `scripts/run_all.py` (~1.2 h) |
| 5 UI | `5/` | ✅ Done: 8 tabs incl. live forecasting; 10/10 tests; browser-checked | `5/run.sh` or `5/run.ps1` |
| Report / root files | root | ✅ Report regenerated from the results (24 pages); stale root files removed | `./5/scripts/compile_report.sh` |

Nothing is committed. Old files deleted from these folders are staged as `git rm`; new files are untracked.

## 2. Setup on the new machine

1. **Copy the git-ignored data**, or regenerate it in stage order:
   * `dataset/`: raw CPCB, ERA5 and FIRMS data plus metadata. **Required.**
   * `1_preprocesssinng and EDA/data/` (163 MB)
   * `2_FeatureEngineering/data/` (459 MB)
   * `3_ModelAnalysis/data/` (131 MB: trained models in `models/` and predictions in `predictions/`). Copy it; rebuilding takes ~1.5 h.
   * `5/artifacts/replay.parquet`. Rebuild it with `python 5/scripts/export_app_data.py` (~15 s).
2. **Create a fresh venv.** Do not copy `.venv/`.
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r 5/requirements.txt nbformat nbclient ipykernel matplotlib
   ```
   **scikit-learn must stay at 1.9.1.** The saved models in `3_ModelAnalysis/data/models/*.joblib` were pickled with it.
3. Sanity check: `python 5/scripts/export_app_data.py`. Its output should end with `"parity_ok": true`.

## 3. Remaining work

**Update, 30 Nov 2026 evening:** everything below is done: stage 4 complete, UI tested (including a new live-forecast tab),
report regenerated, stale root files removed (`PROJECT_FLOW.txt` was untracked and is gone). Only committing remains, and it is the user's
call. The steps are kept for reference when re-running.

### Reference: original remaining steps

### 3.1 Stage 4: run the remaining analyses (sequentially; they OOM-killed each other on a 13 GB laptop)
```bash
cd 4_AdditionalAnalysis/scripts
python 01_ablation.py      # A: 77 fits (7 models x 11 variants); ~45 min with n_jobs=4
python 03_explain.py       # F: permutation importance, SHAP, partial dependence + physics check; ~15-20 min
python 04_efficiency.py    # C (bonus): latency/size/time vs accuracy; ~2 min; run when the machine is idle (it times things)
```
`02_errors.py` (E) has already run. Its outputs are in `results/` and `results/figures/`.

With more RAM, raise `n_jobs` in `01_ablation.py` (`Parallel(n_jobs=4, …)`). Each worker uses about 0.6–1 GB.

### 3.2 Stage 4: notebook + README
* Write `4_AdditionalAnalysis/scripts/build_notebook.py`, following the pattern of `3_ModelAnalysis/scripts/build_notebook.py`: markdown and
  code cells that read `results/*.csv|json` and `results/figures/*.png`, executed with nbclient. Then rewrite `README.md`. The current README
  and `04_Additional_Analysis.ipynb` are **old and stale**.
* **Write conclusions only after reading the results.** In stage 3, several pre-written claims turned out false.
* The PDF needs **3 of 6** analyses, systematically across all models: we do **A, E, F**, plus **C** as a bonus.

### 3.3 Stage 5: test and check the UI
```bash
python 5/tests/test_app.py          # backend, parity, leakage, AppTest of every tab
./5/run.sh                          # then open http://localhost:8501 and click through all 7 tabs
```
The app loads all 7 models (~1 GB RAM). The default view is Delhi DL001, 4 Nov 2019 09:00.

### 3.4 Report and root clean-up
* `Air_Quality_Project_Report.tex/.pdf` and `5/scripts/build_latex_report.py` read **old** stage-3 files (e.g. `run_manifest.json`,
  `5/artifacts/verification.json` with the old schema). Rewrite the report generator from the new results.
* Stale root files: `README.md`, `PROJECT_FLOW.txt`, `_70Features_final.parquet` (the old 70-feature leaky matrix). Update or remove them.

---

## 4. Decisions that must not be reversed

* **70+ model features** (team decision; stricter than the PDF's 50+). We use 80, selected from 110.
* **`archive/` is read-only.** It holds the old pipeline. Logic may be *rewritten* from it, never imported, edited or run.
* **No `git push`, and no Claude co-author trailers** on commits.
* **Leakage rules.**
  * Every QC rule, gap-fill step and feature is causal. Stage 2's truncation test re-runs the whole pipeline on data cut at 2019-11-10 and
    must report zero differences.
  * `AQI` / `AQI_Bucket` are dropped at load.
  * Never use `split`, `target_year`, `fold_city`, ids, `target_*`, `abl_tgt_*` (target-hour weather, ablation only), `is_lockdown` or
    `covid_phase` as model inputs.
* **Splits by target time:** train 2015–18, validation 2019 (tuning, thresholds, feature selection), test Jan–Jun 2020 (**report once, never tune on it**).
* **Validation scenarios** (stage 2 §7): known stations (primary), new stations (`station_in_train == False`), leave-city-out (`fold_city`, 5
  folds), walk-forward (`target_year`).

## 5. Key results (for the report and viva)

* **Data:** 2.59 M station-hours, 110 stations, 26 cities; 1.92 M usable rows; the modelling sample is 299,977 rows (proportional, stratified).
  Imputation: the causal chain beats the old training-profile fill (PM2.5 normalised MAE 0.26 vs 0.47).
* **PCA:** 42 of 80 components for 95 % of the variance. It **made every model worse**.
* **2020 test, no PCA:** persistence MAE 23.52.

  | Model | Test MAE |
  |---|---|
  | Random Forest | **21.55** |
  | Gradient Boosting | 21.72 |
  | LightGBM | 21.93 |
  | CatBoost | 22.31 |
  | XGBoost | 22.40 |
  | Decision Tree | 22.78 |
  | **AdaBoost** | 24.56 (worse than persistence; over-forecasts by about +10) |

* **Alerts:** every family beats persistence (F1 0.69–0.72 vs 0.68; PR-AUC 0.74–0.78 vs 0.72). The direct classifier is only marginally
  better than alerts derived from the forecast.
* **Where the skill is:** known stations and winter (+10–17 %). Little or none at new stations or during the lockdown. Walk-forward 2018 and 2019: every
  family beats persistence. Leave-city-out: only Random Forest beats persistence in all 5 folds.
* **Main weakness:** forecasts are pulled towards the mean. Clean hours are over-forecast (+13 µg/m³) and the worst 1 % under-forecast
  (about −160). On small day-to-day changes (40 % of hours) persistence beats every model. The 5 % of hours with changes > 100 µg/m³ carry 27 % of the error.
  The tree models' errors are 0.9+ correlated, so an ensemble of the top 3 gains almost nothing (21.54 vs 21.55).

## 6. Pitfalls already hit

* **OOM kills:** never run the stage-4 analyses, the UI export or the app tests at the same time on a small machine.
* **`pgrep -f <script>` wait loops** match their own command line and never exit. Don't use them.
* **Disk:** the old laptop had < 4 GB free. The large parquet files are written with zstd compression.
* **pandas 3:** `to_numpy()` can return read-only arrays; use `.copy()` before modifying them. Use `df["ffill"]`, not `df.ffill`, for a column
  with that name.
* **Pre-written conclusions:** stage 3 claimed "every model beats persistence" (false: AdaBoost) and "post-monsoon gains most" (false:
  winter). Verify against the CSVs before writing text.
