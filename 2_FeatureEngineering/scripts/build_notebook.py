"""Write and execute 02_Feature_Engineering.ipynb from the saved results."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Stage 2 — Feature engineering, leakage audit and feature selection

Input: `../1_preprocesssinng and EDA/data/hourly_prepared.parquet` (QC-cleaned, causally gap-filled hourly grid with targets and splits).
Output: **`data/final_dataset.parquet`** — the modelling table used by every model in stage 3 (same rows, same splits, same target).

| PDF requirement | Where |
|---|---|
| ≥ 50 features from merged sources and feature engineering (team target: **70+**) | §1–§2: 110 candidates, 80 selected |
| Lag, rolling and calendar features computed only from past data | §1, verified in §4 |
| Merged sources documented: origin, time and space alignment | §2 |
| Additional sources searched, evaluated and justified; licence and quality caveats | §2.1–§2.2 |
| Spatial dependence: scenario decided, validation designed (station-aware folds) | §7 |
| Representative sample ≥ 100,000 rows preserving stations, seasons, years | §3 |
| Leakage audit: a table of every feature group and why it is safe | §4 |
| Scaling fitted on training data | §6 |
| Feature selection (also used by analysis A) | §5 |

Pipeline (from the repository root, ~10 min): `python 2_FeatureEngineering/scripts/run_all.py`
`01_build_features.py` → `02_leakage_audit.py` → `03_select_features.py` → `04_validation_design.py` → `build_notebook.py`
""")
code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 120)
R = Path('results'); FIG = R / 'figures'
def show(name, width=850): display(Image(filename=str(FIG / name), width=width))
def j(name): return json.loads((R / name).read_text())
""")

md("""
## 1. Candidate features (110)

Every row is station *s* at issue hour *t*. Each feature declares which information it uses (`timing`).
""")
code("""
cat = pd.read_csv(R / 'feature_catalogue.csv')
cat.groupby('group').agg(features=('feature', 'size'), source=('source', 'first'), example=('feature', 'first'))
""")
code("cat")
md("""
Design choices, each motivated by the stage-1 EDA:

* **Pollutant history** — current values, lags at 1–3, 6, 12, 24, 48, 72 and 168 h (autocorrelation peaks at 24-h multiples), rolling
  mean/max/min/std over 6/24/72/168 h, trend (1-h and 24-h change, 12-h EWM, deviation from the 7-day mean) and the PM2.5/PM10 ratio
  (combustion vs dust). Windows are right-aligned on *t* (inclusive).
* **Neighbour stations** — same-city stations correlate at r ≈ 0.92, and their readings at *t* are available at *t*: city mean (excluding the
  station itself), its 24-h mean, nearest-station PM2.5 and distance.
* **Missingness** — dropout is informative (U-shaped in pollution level) and some sensors never existed, so per-pollutant flags, valid-hour counts
  and "share of last 30 days with PM10" let the model discount filled values.
* **Meteorology** — dispersion physics: boundary-layer height, wind, ventilation index (BLH × wind), humidity, rain, temperature range (inversion
  proxy), pressure tendency and a stagnation count.
* **Fires** — crop-residue burning: counts within 100/300 km over 24/72/168 h, fire radiative power and an upwind-weighted count.
* **Calendar of the target hour** — hour, weekday, month and day-of-year cycles (sine/cosine), weekend, holidays, Diwali window.
* **Station** — latitude and longitude only. Station/city IDs are *not* features (they cannot generalise to new stations); they remain keys.
""")

md("""
## 2. Source alignment (time and space)

| Source | Origin / licence | Spatial alignment | Temporal alignment (all IST) |
|---|---|---|---|
| CPCB station-hour pollutants | Central Pollution Control Board via Kaggle (public) | the station | hourly average labelled *t*; inputs use labels ≤ *t* |
| ERA5 reanalysis (12 variables) | Copernicus C3S via Open-Meteo (CC-BY 4.0) | nearest 0.25° grid cell to each station (39 cells) | ERA5 is UTC on the hour = IST hh:30; the value valid at UTC *u* serves IST issue hour *u* + 6 h, i.e. the latest hour that has already happened at *t* |
| NASA FIRMS VIIRS active fires | NASA LANCE FIRMS (open) | great-circle distance from each station (100 / 300 km) | detection time (UTC → IST) **+ 3 h delivery latency**, rounded up; counted only once available |
| Calendar (holidays, Diwali, lockdown) | Government of India gazette / public calendars | national | the **target** date (known in advance) |
| Station coordinates | data.gov.in + geocoding | — | static |

Upwind weighting uses the ERA5 wind direction at the station's cell at the fire's detection hour:
weight = max(0, cos(bearing to fire − wind-from direction)).

### 2.1 Which additional sources, and why

The PDF asks us to search for, evaluate and justify additional sources. The constraint that decides most choices is **hourly coverage
of every station for the whole 2015-01 → 2020-06 period**, because training starts in 2015.

| Candidate | What it offers | Decision | Reason |
|---|---|---|---|
| **ERA5 reanalysis** (Copernicus) | hourly, gap-free, 0.25°, includes boundary-layer height | **used** | Only source with hourly BLH, wind, humidity, rain and radiation for every station, 2015–2020 and without gaps. BLH and ventilation are the main drivers of dispersion. |
| ERA5-Land | 0.1°, land surface only | not used | Has no boundary-layer height, which is the key dispersion variable. |
| NASA POWER | daily/hourly, 0.5° | not used | Coarser, and it has no boundary-layer height. |
| IMD / NOAA ISD station observations | real observations | not used (operational swap) | Hourly IMD data is not openly downloadable. ISD covers only airports, with gaps. This is the right source for a deployed system. |
| MERRA-2 / CAMS composition | modelled aerosols / forecasts | not used | MERRA-2 is coarser (0.5° × 0.625°). The CAMS forecast archive would add a model's own PM forecast, which is future work. |
| **NASA FIRMS VIIRS 375 m** | active fires, near-real-time | **used** | Crop-residue burning drives the Oct–Nov peak in the north. VIIRS sees small agricultural fires that 1 km MODIS misses. |
| MODIS fires / MODIS-VIIRS AOD | 1 km fires; aerosol optical depth | not used | Coarser fires; AOD is missing under cloud and haze, exactly on polluted days. |
| Sentinel-5P (NO2, CO, SO2) | daily columns | not used | Starts mid-2018, so the 2015–17 training years would have no values. One overpass per day, with cloud gaps. |
| OpenAQ | global aggregator | not used | For India 2015–2020 it mirrors CPCB; it adds no stations, but does add duplicate and unit risks. |
| Holiday / Diwali / lockdown calendar | festival and policy dates | **used** | Firecracker spikes are known in advance. |
| Traffic, land use, population | emission context | not used | No consistent open hourly data for these cities. Latitude/longitude and neighbour features stand in for static location effects. |

### 2.2 Licensing and quality caveats

| Source | Licence / terms | Quality caveats and how they are handled |
|---|---|---|
| CPCB station-hour (Kaggle compilation) | Underlying data published by CPCB (Government of India); compilation redistributed on Kaggle under the dataset page's terms | Sensor faults, placeholder zeros, unit errors (stage 1 cleaning rules); network growth 2015→2020; uneven sensor coverage (missing-value flags). |
| ERA5 via Open-Meteo | Copernicus licence (free use with attribution); Open-Meteo API output CC BY 4.0 | A 0.25° cell (~28 km) smooths city-scale wind and temperature; BLH is a model quantity; published about 5 days late (documented as a stand-in for observations). |
| NASA FIRMS VIIRS | NASA open data, citation requested | Two overpasses a day (~01:30 and 13:30 local), so fires between passes are missed. Smoke or cloud can hide fires; industrial heat sources are excluded with `type == 0`; low-confidence detections are dropped. |
| Station coordinates | data.gov.in (Government Open Data License – India); OpenStreetMap Nominatim (ODbL) for the rest | Geocoded stations may be off by ~1 km. That is negligible at the 0.25° ERA5 scale and the 100 / 300 km fire radii. |
| Calendar | public government calendars | Lockdown dates are national; state-level differences are ignored, which is one reason lockdown is not a feature. |
""")

md("## 3. Sample used for modelling")
code("""
b = j('build_manifest.json')
display(pd.Series({k: b[k] for k in ('usable_rows', 'sample_rows', 'sampling', 'sampling_fraction', 'seed', 'max_composition_gap_pp')}).to_frame('value'))
pd.DataFrame(b['full_vs_sample']).round(3)
""")
code("""
comp = pd.read_csv(R / 'sample_composition.csv')
comp[comp.dimension.isin(['split', 'target_year', 'season'])].round(4)
""")
md("""
Features are computed on the **complete** hourly grid (so every lag and window is exact) and only then are rows sampled. The sample keeps the same
sampling rate in every station × target-year × month cell, so all 107 stations, every season and every year keep their population share (the
largest difference is shown above, in percentage points), and the target distribution is unchanged. ~300k rows is 3× the PDF minimum and keeps
the slow prescribed models (Random Forest, AdaBoost, sklearn Gradient Boosting) trainable on a laptop. The full 1.9 M-row table
(`data/features_full.parquet`) is kept for the UI and for any analysis that needs complete time series.
""")

md("""
## 4. Leakage audit

### 4.1 Feature-group table
""")
code("pd.read_csv(R / 'leakage_audit.csv')[['group', 'information used', 'available at t?', 'verdict', 'reason']]")
md("""
**Meteorology statement (PDF requirement).** We use *observed* weather at or before the issue time, never at the target time. ERA5 is a
reanalysis published with a few days' delay, so here it stands in for what an operational system gets in real time from station observations or the
NWP analysis at *t*. Weather at the target hour (`abl_tgt_*`) is kept outside the feature set solely to measure, in the analysis stage, how much a
perfect weather forecast would add (nowcast upper bound).

### 4.2 Automated checks
""")
code("""
chk = j('leakage_checks.json')
pd.Series(chk).to_frame('result')
""")
md("""
**Truncation test.** The whole pipeline — QC, gap filling and all 110 features — was re-run on raw CPCB, ERA5 and FIRMS data deleted after
10 Nov 2019 23:00 and compared with the full run on all 1.42 M station-hours up to that moment, including the final 24 h. A feature that uses any
future information (a centred window, a next-hour value, a look-ahead QC rule, a profile fitted on later data) changes when the future is deleted.
**No feature changed in any row.** The test is sensitive: two deliberately leaky control columns (next-hour PM2.5 and a centred 5-h mean) were
flagged in every row where they could see past the cutoff.
""")
code("""
t = pd.read_csv(R / 'leakage_truncation.csv')
pd.concat([t[t.feature.str.startswith('CONTROL')], t[~t.feature.str.startswith('CONTROL')].head(8)])
""")

md("""
## 5. Feature selection

1. **Protected set** (15) — physically meaningful drivers kept regardless of rank so that interpretation (analysis F: partial dependence on wind,
   humidity, boundary layer) is possible: current and neighbour PM2.5, wind speed, humidity, BLH, ventilation, temperature, 24-h rain, stagnation,
   hour and month cycles, fire counts.
2. **Redundancy** — greedy removal of near-duplicates (|Spearman| ≥ 0.98 on training rows).
3. **Importance** — LightGBM fitted on 2015–18, permutation importance (increase in MAE when a feature is shuffled) on 2019.
4. **Cut-off** — validation MAE for 70 … all features; the smallest count within 0.5 % of the best is chosen. The 2020 test set is never used.
""")
code("pd.read_csv(R / 'redundant_features.csv')")
code("show('feature_importance.png', 700)")
md("""
Current PM2.5 and its recent smoothed history dominate, as the 0.94 one-hour autocorrelation predicts. Latitude ranks third: it separates the
Indo-Gangetic plain's winter regime from the cleaner south. Surface pressure, ventilation and boundary-layer height — the dispersion physics — and
week-long fire counts follow. These rankings are physically sensible.
""")
code("""
show('selection_curve.png', 750)
pd.read_csv(R / 'selection_curve.csv')
""")
code("""
m = j('selection_manifest.json')
display(pd.Series({k: m[k] for k in ('candidates', 'after_redundancy', 'selected_count', 'rule', 'validation_mae_selected',
                                     'validation_mae_best', 'validation_mae_persistence')}).to_frame('value'))
show('feature_families.png', 750)
""")
md("""
The curve is flat between 70 and 100 features (within ~1 %), so the exact count matters little; the rule picks the smallest count within 0.5 % of
the best. With default hyper-parameters the selected set already beats persistence on the 2019 validation rows by about 12 %.
""")
code("""
d = pd.read_csv(R / 'feature_dictionary.csv')
d[d.selected][['feature', 'group', 'timing', 'description', 'perm_importance_mae', 'protected']].sort_values('perm_importance_mae', ascending=False)
""")

md("""
## 6. Scaling and the hand-over to stage 3
""")
code("""
sc = j('scaler.json')
print(len(sc['continuous']), 'continuous features standardised (mean/std of training rows);', len(sc['binary_unscaled']), 'binary flags left as 0/1')
f = pd.read_parquet('data/final_dataset.parquet')
print(f.shape)
f.groupby('split').agg(rows=('target_pm25_t24', 'size'), stations=('StationId', 'nunique'),
                       new_stations=('station_in_train', lambda s: int((~s).sum())), poor_rate=('target_poor_t24', 'mean')).reindex(['train', 'val', 'test'])
""")
md("""
| File | Use |
|---|---|
| `data/final_dataset.parquet` | ids, targets, `split`, `target_year`, `station_in_train`, `fold_city`, lockdown/COVID context, `abl_tgt_*` ablation columns and the 80 selected features (unscaled) — tree models, UI |
| `data/final_dataset_scaled.parquet` | identical, features standardised with training statistics — PCA (fit PCA on training rows only) |
| `data/features_full.parquet` | all 1.92 M usable rows × all 110 candidates — UI history, robustness and error analysis |
| `results/feature_dictionary.csv` | every candidate: group, source, timing, description, importance, redundancy, protected/selected, leakage verdict |
| `results/selection_manifest.json` | the ordered list of selected features |

```python
import json, pandas as pd
d = pd.read_parquet('2_FeatureEngineering/data/final_dataset.parquet')
X_cols = json.load(open('2_FeatureEngineering/results/selection_manifest.json'))['selected_features']
train, val, test = (d[d.split == s] for s in ('train', 'val', 'test'))
y = 'target_pm25_t24'            # classification label: 'target_poor_t24'
```
Never use `split`, `target_year`, `fold_city`, ids, `target_*`, `abl_tgt_*`, `is_lockdown` or `covid_phase` as model inputs.
""")

md("""
## 7. Validation design: known stations, new stations, new cities

The PDF asks us to decide whether we predict for known stations, new stations or new cities, and to design validation to match.

**Decision.** The board forecasts for stations it already operates, so the **primary scenario is known stations with a chronological split**:
fit on 2015–18, tune on 2019, report once on Jan–Jun 2020. Stage 1 showed same-city stations correlate at r ≈ 0.92 and the network keeps growing,
so a single pooled score would hide how the model does where it has no history. Three further views are therefore fixed now, before any model
is trained:

| Scenario | Rows | How |
|---|---|---|
| Known stations (primary) | test rows with `station_in_train == True` | chronological train → val → test |
| New stations | test rows with `station_in_train == False` (33 stations) | same model; metrics reported separately |
| New cities | `fold_city` (5 grouped folds; a city is never split) | for fold *k*: fit on **train-period** rows of the other folds, evaluate on **2019** rows of fold *k*. This is out of sample in space and time, and the test period stays untouched. |
| Walk-forward | `target_year` | fit ≤ 2017 → evaluate 2018; fit ≤ 2018 → evaluate 2019. 2019 covers the Oct–Dec burning season that the 2020 test lacks. |
""")
code("""
display(pd.read_csv(R / 'city_folds.csv'))
v = j('validation_design.json')
pd.DataFrame(v['secondary_scenarios']).T
""")
md("""
Delhi (38 stations, ~43 % of rows) is one city, so it forms its own fold; the other four folds are balanced by rows. Fold Poor rates differ a lot
(Delhi 43 %, southern folds 8–12 %). Leave-city-out results must therefore be read per fold, not only as an average.

## 8. Checklist against the problem statement (stages 1–2)

| PDF item | Status |
|---|---|
| ≥ 100,000 real records, ≥ 50 features (team: 70+) | 299,977 rows (1.92 M available), 80 features from 110 candidates |
| Genuine sources; additional sources searched, evaluated, justified; alignment, licence and quality documented | §2, §2.1, §2.2 |
| Sampling justified, preserving stations, seasons and years | §3 |
| Target and horizon defined; every feature available at issue time | stage 1 §3; §4 truncation test |
| AQI / derived labels excluded; no same-time target; past-only windows | §4 |
| Observed vs forecast weather stated | §4.1 |
| Chronological validation; persistence reference | splits; §5 (persistence on validation) — full baselines in stage 3 |
| Missingness explored, indicators, ≥ 2 imputation strategies compared | stage 1 §7–§8; §1 (flags) |
| Faulty readings detected without deleting real episodes | stage 1 §6 |
| Spatial dependence: scenario decided, validation designed | §7 |
| Class imbalance and extremes checked; suitable metrics named | stage 1 §9 |
| EDA: stations, cities, time span, frequency, pollutants, units, seasonal and daily patterns | stage 1 §1–§5 |
| Leakage audit table | §4.1 (+ automated checks §4.2) |
| Splits, scaling, lag, rolling and calendar features | §1, §6, §7 |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, HERE / "02_Feature_Engineering.ipynb")
print("notebook written and executed")
