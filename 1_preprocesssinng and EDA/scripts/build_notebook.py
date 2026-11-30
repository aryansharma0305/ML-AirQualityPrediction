"""Write and execute 01_EDA_and_Preprocessing.ipynb from the saved results (no heavy computation inside)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 1 — Exploratory Data Analysis & Preprocessing

**Task (fixed here, used by every later stage).** For CPCB station *s* at issue hour *t* (IST), forecast the
**PM2.5 concentration at exactly t + 24 h** (regression). The early-warning label **"Poor or worse" = PM2.5 > 90 µg/m³**
at t + 24 h (classification) is derived from the same target. Every model input must be available at *t*.

| PDF requirement (EDA & Preprocessing, 2 marks) | Where |
|---|---|
| Stations, cities, time span, sampling frequency, pollutants, units | §1–§2 |
| Seasonal and diurnal patterns, temporal structure | §4 |
| Target, relevant features, class balance, outliers, spatial structure | §3, §5, §6, §9 |
| Cleaning and faulty sensor readings, with justification | §6 |
| Missingness by station / season / year / pollutant; ≥ 2 imputation strategies compared | §7–§8 |
| Leakage audit table | §10 (full automated audit in stage 2) |
| Chronological / station-aware splits, scaling, lag / rolling / calendar features | §10 and stage 2 |

Pipeline (run from the repository root, ~5 min): `python "1_preprocesssinng and EDA/scripts/run_all.py"`
`01_clean.py` → `02_eda.py` → `03_missingness.py` → `04_imputation.py` → `build_notebook.py`.
All statistics below use **every** station-hour (no sampling) unless stated.
""")
code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 200); pd.set_option('display.precision', 3)
R = Path('results'); FIG = R / 'figures'
def show(name, width=900): display(Image(filename=str(FIG / name), width=width))
def j(name): return json.loads((R / name).read_text())
""")

md("""
## 1. Data source and structure

The primary dataset is the **CPCB station-level hourly file** from *Air Quality Data in India (2015–2020)* (Kaggle compilation of the
Central Pollution Control Board network), which satisfies the PDF's "real monitoring network, ≥ 100,000 records" rule many times over.
Two further public scientific sources are merged in stage 2: **ERA5 reanalysis** (Copernicus, via Open-Meteo; 39 grid cells, one per
station cluster, nearest 0.25° cell) and **NASA FIRMS VIIRS** active-fire detections (crop-residue burning). A holiday/Diwali/lockdown calendar
and station coordinates (data.gov.in, geocoded where missing) are context metadata.
""")
code("""
ov = j('dataset_overview.json')
pd.Series({k: v for k, v in ov.items() if k not in ('raw_columns', 'dropped_columns')}, name='value').to_frame()
""")
md("""
**Sampling frequency.** Every timestamp is a whole hour, consecutive readings of a station are exactly one hour apart and there are no
duplicate station-hours, so the file is already a complete hourly grid (absent readings are NaN, not missing rows).

**Columns removed at load time**
""")
code("pd.DataFrame(ov['dropped_columns'].items(), columns=['column', 'reason'])")
md("""
`AQI` is a deterministic function of the same-hour pollutant sub-indices (its rank correlation with same-hour PM2.5 is shown in the table
above). Keeping it, or its bucket, would hand the model the answer, so both are dropped before anything else happens.

### Pollutants and units
""")
code("pd.read_csv(R / 'pollutant_summary.csv')")
md("""
All concentrations are µg/m³ except CO (mg/m³), as published by CPCB. Every pollutant is strongly right-skewed (median ≪ 99th percentile),
there are **no negative values**, but **exact zeros** appear in large blocks for NOx, CO, benzene and toluene — a "not measured"
placeholder, not a real concentration (handled in §6). The maxima at 500/999/1000 are instrument ceilings.
""")

md("## 2. Stations, cities and time span")
code("show('station_map.png', 650)")
code("show('network_growth.png')")
md("""
The network grows from ~15 stations in 2015 to 100+ in 2020 (most growth in 2018). Consequences:
* any row-based sample is dominated by 2018–2020 — stage 2 samples **proportionally within station × year × month** so this mix is kept, not distorted;
* the validation and test periods contain stations with **no training history** (next table) — evaluation must separate known and new stations.
""")
code("""
facts = j('eda_facts.json')
pd.DataFrame(facts['stations_by_split']).T
""")
code("pd.read_csv(R / 'station_inventory.csv').head(10)")

md("""
## 3. Target variable

* **Regression target:** `target_pm25_t24` = QC-cleaned, *measured* PM2.5 at t + 24 h. Rows whose target is missing are not used (a target is never imputed).
* **Classification label:** `target_poor_t24` = target > 90 µg/m³, the lower bound of CPCB's "Poor" category — the level at which a board would warn.
* **Horizon 24 h:** long enough for an operational warning, and it makes the persistence baseline (tomorrow = today, same hour) well defined.
* Issue hours in a station's first 168 h are dropped (warm-up: the longest lag/rolling window is one week).
""")
code("show('target_distribution.png')\npd.read_csv(R / 'target_percentiles.csv', index_col=0).T")

md("## 4. Patterns: distributions, seasonality, diurnal cycle and temporal memory")
code("show('pollutant_distributions.png')")
code("show('seasonal_city_heatmap.png', 800)")
md("""
**Seasonality** is the dominant signal in the north (Delhi, Lucknow, Patna, Gurugram: medians of 150–200 µg/m³ in Nov–Jan versus ~35–40 in the
monsoon) — winter inversions, crop-residue burning and Diwali. Southern and coastal cities (Bengaluru, Chennai, Thiruvananthapuram) are flatter
and cleaner. → month/day-of-year cycles, fire counts and location are needed as features.
""")
code("show('diurnal_by_season.png')")
md("""
**Diurnal cycle:** concentrations build up after sunset (shallow night-time boundary layer traps emissions) and reach a minimum mid-afternoon when
mixing is deepest; the amplitude is largest in winter. → the hour of the target, boundary-layer height and ventilation are needed as features.
""")
code("""
show('acf_pm25.png')
{k: round(v, 3) for k, v in facts.items() if k.startswith('acf')}
""")
md("""
**Temporal memory:** autocorrelation is 0.94 at 1 h, still 0.71 at 24 h and 0.52 at one week, with bumps at every 24 h multiple. This justifies
the lag set (1, 2, 3, 6, 12, 24, 48, 72, 168 h) and rolling windows (6–168 h) — and is why **persistence is a strong baseline that every model must beat**.
It is also why random train/test splits are invalid: neighbouring hours are near-copies of each other.
""")
code("show('pollutant_correlation.png', 650)")

md("## 5. Spatial structure")
code("""
show('spatial_correlation.png')
{k: round(v, 3) for k, v in facts.items() if k.endswith('_r')}
""")
md("""
Daily PM2.5 at two stations of the same city correlates at a median **r ≈ 0.92**; stations in different cities ≈ 0.53, falling with distance.
Two consequences:
1. **Validation:** a random row split would put a Delhi station's day in training and its neighbour's same day in test — information leakage.
   Splits are chronological, and later evaluation reports known-station vs new-station (33 test stations have no training rows) and
   leave-one-city-out results.
2. **Features:** other stations' readings *at t* are legitimately available at forecast time, so stage 2 adds same-city and nearest-station features.
""")

md("""
## 6. Faulty readings: detection and treatment

Every rule judges a reading at *t* using only information available at *t* (that reading, the station's past, and other stations at the same hour).
A rule that looks at the next hour would leak the future into the inputs. Flagged readings become missing (NaN) and are handled in §8;
nothing is interpolated here, and **real extremes are kept** (no clipping, no outlier deletion).

| Rule | Detects | Test (all causal) | Why it does not delete real episodes |
|---|---|---|---|
| R1 | impossible values | value < 0 | none exist |
| R2 | "not measured" placeholders | exactly 0.0 | a continuous analyser never reads exactly 0 for these gases; zeros come in long blocks |
| R3a | CO unit/instrument fault | station's trailing 30-day median > 5× network trailing 30-day median | CO mixes regionally; a 10–30× level is not physical. Applied only to CO, where it is checkable (NO and VOCs vary legitimately by 10× near roads) |
| R3b | O3 analyser fault | trailing 30 days: night (00–05 h) median > afternoon (12–16 h) median **and** level > 2× network | ozone is photochemical — it must peak in daylight; requiring both symptoms avoids flagging winter lows |
| R4 | stuck sensor | ≥ 12 consecutive identical values (flagged from the 12th hour) | real hourly averages essentially never repeat exactly for half a day |
| R5 | isolated spike | > 4× past-24 h median, by more than half the training 99th percentile, previous hour not elevated, **not corroborated** by another same-city station or the PM2.5/PM10 partner rising ≥ 2×, outside the Diwali window | city-wide or multi-pollutant episodes are corroborated and kept; only the first hour of an uncorroborated jump can be removed |
| R6 | instrument saturation without build-up | PM ≥ 999 while the previous 24 h median < 150 | saturation during a sustained build-up (real extreme) is kept |
""")
code("""
q = pd.read_csv(R / 'qc_summary.csv')
tab = q[q.rule.str.startswith('R')].pivot_table(index='rule', columns='pollutant', values='removed', aggfunc='sum').fillna(0).astype(int)
cols = ['pm25','pm10','no','no2','nox','nh3','co','so2','o3','benzene','toluene']
display(tab[cols])
info = q[q.rule.str.startswith('info')][['rule','pollutant','removed']]
info
""")
code("show('qc_examples.png')")
md("""
R2 (placeholder zeros) removes the most readings, concentrated in NOx, CO and the VOCs. Instrument faults (R3) are confined to a handful of stations
(GJ001 CO; DL028, DL031, TN002 O3). R5 removes < 0.05 % of PM2.5 readings, each an isolated one-hour jump; hundreds of
larger corroborated jumps are kept (`info` rows).

### Outliers: flagged, not removed
""")
code("""
show('outliers_by_month.png')
o = pd.read_csv(R / 'outlier_summary.csv'); o[o.pollutant.isin(['pm25','pm10','no2','co'])]
""")
md("""
Readings beyond the training 0.1 %/99.9 % fences cluster in Oct–Jan — exactly the stubble-burning/Diwali/inversion season — so they are genuine
pollution episodes, the events the board most needs to forecast. They are not clipped or deleted; tree models are insensitive to their scale and
the error on the top 1 %/5 % of targets is reported separately in the benchmark.
""")

md("## 7. Missingness")
code("""
show('missing_pollutant_year_season.png')
pd.read_csv(R / 'missing_by_pollutant.csv', index_col=0)[['missing_raw_pct', 'missing_after_qc_pct']].T
""")
code("show('missing_station_pollutant.png', 520)")
code("pd.read_csv(R / 'stations_without_sensor.csv', index_col=0).T")
md("""
Missingness is **structural** first: many stations never had a given sensor (e.g. 18 stations without PM10, 27 without NH3). Those series are
not outages and must not be "filled" as if they were measured — they get a flag (`pm10_reported_frac_30d`, `is_missing_*`) and a constant.
Year-wise missingness falls as the network matures.
""")
code("show('gap_lengths.png')")
md("""
Most gaps are short (43 % of PM2.5 gaps last one hour), but most *missing hours* sit in multi-week outages — so a method must work both for
1-hour holes and for long gaps, and forward fill alone cannot.
""")
code("""
show('missing_vs_level.png')
pd.read_csv(R / 'missing_vs_pm25_level.csv').iloc[[0, 1, 9, 18, 19]]
""")
md("""
**Missingness is informative:** the chance that the next PM2.5 reading is missing is 3–4× higher after near-zero readings (failing sensors drift low)
and rises again in the top 5 % bin. Rows are therefore never deleted for missing *inputs*, and missingness indicators are kept as model features.
""")

md("""
## 8. Imputation: four strategies compared on realistic gaps

**Experiment.** In 2019 (validation year — never the test period), 3,000 stretches of real readings per pollutant were hidden, with gap lengths
drawn from the empirical 2015–18 gap-length distribution. Each strategy then filled them exactly as it would in production — seeing only the masked
series — and was scored against the hidden truth.

| Strategy | Uses | Causal? |
|---|---|---|
| Forward fill | last observed value of the station | yes |
| Same-city stations | mean of the other stations of the city at the same hour | yes (same hour) |
| Station 14-day same-hour median | the station's median at this hour over the previous 14 days | yes |
| Training station×month×hour median (old pipeline) | median over all of 2015–18 | **no** for training rows (uses later years) |
| Linear interpolation | the readings before **and after** the gap | **no** — reference only |
""")
code("show('imputation_pm25_by_gap.png')")
code("""
s = pd.read_csv(R / 'imputation_summary.csv')
s.pivot(index='pollutant', columns='key', values='nmae').loc[cols].round(3)
""")
code("show('imputation_all_pollutants.png')")
md("""
**Decision.** Forward fill is best for the first few hours of a gap and then degrades; the same-city signal is the best long-gap estimate for PM
(where one exists), the station's own 14-day same-hour profile for the gases. The **chosen chain** — forward fill for *k* hours, then the better of
neighbour/profile, then the other, then the training median — is chosen per pollutant on the validation-year gaps (table below). It beats the
old training-profile fill for every pollutant (PM2.5: normalised MAE 0.26 vs 0.47) and even beats non-causal linear interpolation for PM2.5/PM10, while
using only information available at *t*.
""")
code("""
p = j('imputation_params.json')
pd.DataFrame({'forward-fill hours k': p['ffill_hours'], 'then': {k: ' → '.join(v) for k, v in p['order'].items()},
              'last resort (training median)': p['train_median']}).round(2)
""")
code("pd.read_csv(R / 'imputation_sources.csv', index_col=0).round(3)")
md("""
Share of usable rows by fill source: PM2.5 is observed 95 % of the time; the "training median" rows are almost entirely stations without that
sensor (PM10, NH3, VOCs), which the model can recognise through the missingness features.
""")

md("## 9. Class balance and distribution shift")
code("""
show('class_balance.png')
pd.read_csv(R / 'class_balance.csv', index_col=0)
""")
code("show('poor_share_timeline.png')")
md("""
"Poor" is a minority class (27 % overall) and strongly seasonal. The test period (Jan–Jun 2020) has **no post-monsoon months** and contains the
COVID-19 lockdown, so its Poor share (17 %) is about half of training (33 %). Consequences for later stages: report precision, recall, F1 and PR-AUC
(never accuracy alone) and the error on the top 1 %/5 % of PM2.5; do not resample validation/test; and add a walk-forward check
(train ≤ 2018 → 2019) that covers the Oct–Dec burning season the 2020 test lacks.
""")

md("""
## 10. Splits, leakage guard and hand-over to stage 2

* **Chronological split by target time:** train = targets in 2015–2018, validation = 2019, test = Jan–Jun 2020. Every input of a row precedes its
  target, so no future information can enter training. `station_in_train` marks the 33 test stations with no training history
  (new-station evaluation) and `City` allows leave-one-city-out validation.
* **Spatial scenario (decided in stage 2 §7):** the primary scenario is known stations with a chronological split; new stations are
  reported separately, new cities are tested with 5 grouped leave-city-out folds (`fold_city`), and a walk-forward check covers 2018 and 2019.
* **Fitted quantities use training data only:** R5 spike margins and the last-resort imputation medians come from 2015–18; scaling (stage 2) is fit on training rows.

**Leakage guard for this stage**

| Item | Safe? | Why |
|---|---|---|
| AQI, AQI_Bucket | excluded | computed from the same-hour pollutants (target leakage) |
| QC rules R1–R6 | yes | each uses only the reading, the station's past and other stations at the same hour |
| Gap filling | yes | forward fill, same-hour neighbours and past 14-day profile; training-only constants |
| Targets | label only | measured PM2.5 at t + 24 h; never imputed, never an input |

The complete feature-group leakage audit — with an automated truncation test that re-runs this whole stage on data cut at a date and proves that no
feature changes — is in stage 2 (`2_FeatureEngineering`).

**Output:** `data/hourly_prepared.parquet` — the complete station-hour grid (2.59 M rows) with QC-cleaned readings (`pm25`, …), causally filled
series (`pm25_filled`, …), the fill source (`src_pm25`, …), targets, split and a `usable` flag (1.92 M rows). Stage 2 builds lag, rolling,
neighbour, weather, fire and calendar features from it.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "01_EDA_and_Preprocessing.ipynb")
print("notebook written and executed")
