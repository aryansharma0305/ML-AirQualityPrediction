# How the Dataset Was Built

This document explains how we created the modelling dataset for the *Predicting Air Quality*
project: which sources we used, how we combined them, how we cleaned the data, how we engineered
features and sampled rows, and which file in the repository is the final dataset.

For file-level reference (folder layout, every script's outputs, licences) see
[`dataset/README.md`](dataset/README.md).

---

## 1. Prediction task

**Forecast PM2.5 at each monitoring station 24 hours ahead, every hour.**

| | Definition |
|---|---|
| Unit of data | one row = one **station × hour** *t* (Indian Standard Time). *t* is the moment the forecast is made |
| Regression target | `target_pm25_t24`: PM2.5 (µg/m³) at *t* + 24 h |
| Classification target | `target_poor_t24`: whether that value is **above 90 µg/m³**, the start of CPCB's "Poor" band |
| Rule | every input feature must be known at time *t*. Nothing from the future is used |

We chose an hourly, 24-hour-ahead setup for three reasons. It matches the brief ("identify the days
**and hours** when air quality is likely to become unhealthy"). It gives far more than the required
100,000 rows. And it avoids the AQI leakage problem, because AQI is never used.

---

## 2. Data sources

We combined **four independent sources**, plus two helper sources for station locations.

| # | Source | Provider | What we took | Resolution | Coverage |
|---|---|---|---|---|---|
| 1 | **Air Quality Data in India (Kaggle, v12)**, station-level files | Central Pollution Control Board (CPCB), Govt. of India | 12 pollutants: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene | hourly, per station | 2015-01-01 → 2020-07-01, **2,589,083 rows**, 110 stations, 26 cities |
| 2 | **ERA5 reanalysis** (via the Open-Meteo archive API) | ECMWF / Copernicus Climate Change Service | temperature, dewpoint, surface pressure, precipitation, wind speed and direction, **boundary-layer height**, cloud cover, solar radiation | hourly, 0.25° grid (~27 km) | 2015-01 → 2020-07, 39 grid cells |
| 3 | **NASA FIRMS active fires**, VIIRS S-NPP 375 m | NASA LANCE / FIRMS | every fire detection in India: location, time, fire radiative power, confidence, type | each satellite pass (~01:30 and ~13:30 local) | 2015 → 2020, **3,449,698 detections** |
| 4 | **Calendar** | `holidays` Python package; Diwali dates; Ministry of Home Affairs lockdown orders | public holidays, Diwali (firecracker spikes), COVID-19 lockdown phases | daily | 2015 → 2020 |
| helper | data.gov.in real-time AQI feed | CPCB / MoEFCC | station latitude/longitude | – | 95 of 110 stations |
| helper | OpenStreetMap Nominatim | OSM | locality coordinates | – | the other 15 stations |

**Why these sources:**
- **CPCB** is the official national monitoring network. This is the dataset the brief recommends, and we use its **station-level** files; the brief rejects city-level files as a primary source.
- **ERA5** gives the weather drivers of pollution. Boundary-layer height matters most: a shallow mixing layer on winter nights traps PM2.5 near the ground.
- **FIRMS** captures crop-residue burning in Punjab and Haryana, which drives the October–November smog in Delhi and north India.
- **The calendar** captures Diwali firecracker spikes and the 2020 lockdown, a sudden drop in emissions that also tests how robust the models are.

**Licences:**
- **ERA5:** CC BY 4.0, credit "Contains modified Copernicus Climate Change Service information".
- **FIRMS:** NASA open data.
- **data.gov.in:** Government Open Data Licence – India.
- **OpenStreetMap:** ODbL.

**Considered but not used:**
- **Princeton CPCB archive:** behind a bot check, so it couldn't be downloaded automatically. It would only have been a cross-check.
- **Sentinel-5P NO2:** needs a Google Earth Engine account and only starts mid-2018.

---

## 3. How the sources were combined

```mermaid
flowchart LR
    A[CPCB station_hour<br/>2.59M rows, IST] --> Q[QC cleaning<br/>6 rules]
    Q --> G[Complete hourly grid<br/>per station]
    C[Station coordinates<br/>data.gov.in + OSM] --> E
    C --> F
    E[ERA5 nearest 0.25° cell<br/>UTC → IST] --> M[Merge on<br/>station + hour]
    F[FIRMS fires within<br/>100 / 300 km, UTC → IST] --> M
    K[Calendar<br/>target day] --> M
    G --> I[Imputation<br/>none / ffill / profile]
    I --> FE[Feature engineering<br/>lags, rolling windows]
    FE --> M
    M --> T[Final table<br/>1,923,042 rows × 106 features]
    T --> S[Stratified sample<br/>250,004 rows]
```

### 3.1 Station locations

Kaggle's `stations.csv` has **no coordinates**, but we need them to attach weather and fires.
- **95 stations:** matched by exact name to CPCB's live station list on data.gov.in.
- **15 stations:** renamed or closed since 2020, so we geocoded their locality with OpenStreetMap. That is accurate to 1–2 km, much smaller than one ERA5 cell.

We tried fuzzy name matching and rejected it: every fuzzy match was a *different* station, for
example Kacheripady in Kochi matched a station 200 km away.

### 3.2 Time alignment (all times converted to IST)

| Source | Original time zone | How it is aligned to CPCB hour *t* |
|---|---|---|
| CPCB | IST | as is. Confirmed by the daily cycle: PM2.5 peaks around midnight and is lowest at 16–17 h |
| ERA5 | UTC, on the hour (= hh:30 IST) | use the latest ERA5 hour **at or before** *t*, i.e. ERA5 at UTC *t* − 6 h |
| FIRMS | UTC | a detection counts from the first full IST hour **after** it was made |
| Calendar | date | the calendar of the **target** hour *t* + 24 h, since holidays are known in advance |

### 3.3 Spatial alignment

- **ERA5:** each station takes the **nearest 0.25° grid cell**. The 110 stations fall into 39 cells; the 38 Delhi stations share 4 cells.
- **FIRMS:** for every station and hour, we count fires within **100 km** and **300 km** using great-circle distance. We also weight each fire by whether the wind blows **from the fire toward the station**: weight = max(0, cos(bearing to fire − wind-from direction)).

---

## 4. Cleaning faulty sensor readings

The brief asks us to detect faulty readings without deleting genuine pollution episodes. We
inspected the data and applied six rules. A flagged reading becomes **missing**; nothing is
invented at this stage.

| Rule | What it catches | Readings removed |
|---|---|---|
| R1 Negative values | impossible concentrations | 0 (already removed in this release) |
| R2 Placeholder zeros | exact 0.0. Real analysers never read exactly 0, and zeros appear only in CO, NOx and the BTX gases, in long blocks at specific stations | 1.2 million (mostly Benzene and Toluene) |
| R3 Faulty station series | **GJ001 CO:** 4× higher than every other station and the source of all CO > 50 mg/m³ (unit or instrument error). **DL028 O3:** ~10× other Delhi stations and peaks at **night**, but ozone needs sunlight and should peak in the afternoon | 65,251 |
| R4 Stuck sensor | the same value for ≥ 12 consecutive hours | 0.1–3% per pollutant |
| R5 Isolated spike | a value more than 4× the previous day's median that drops straight back the next hour | < 0.1% |
| R6 Saturation from clean air | PM at the instrument limit (1000) right after a clean day (median < 150) | 482 |

**How genuine episodes are protected:**
- **R5 requires the spike to drop back the next hour.** A simpler rule that only looked at past values would have deleted **766 genuine PM2.5 hours around Diwali**; this one deletes 8.
- **R6 keeps saturation during a real build-up.** 273 readings at the 1000 limit that follow a real episode are kept.

**Xylene was dropped:** it is 78% missing, and 40% of the rest were placeholder zeros.

---

## 5. Feature engineering: 106 forecast features

All features are computed **per station**, on a complete hourly grid, so "1 hour back" really
means one hour back even across sensor outages.

| Group | # | Features | Why |
|---|---|---|---|
| **Pollutants now** | 11 | all pollutants at hour *t* (`pm25_t0`, `pm10_t0`, `no2_t0`, …) | current state; 24 h before the target, so legitimate |
| **Lagged pollutants** | 17 | PM2.5 at 1, 2, 3, 6, 12, 24 and **144 h** back (= same hour one week before the target); PM10 at 1, 24, 144 h; NO2, CO, O3 at 1 and 24 h; 1-hour change in PM2.5 | persistence and the daily/weekly cycle |
| **Rolling statistics** | 21 | PM2.5 and PM10 mean, max and standard deviation over 6, 24 and 72 h; 7-day PM2.5 mean; 24 h NO2 and CO means | trend, peaks and volatility |
| **Meteorology (ERA5)** | 18 | temperature, dewpoint, relative humidity (from T and Td), pressure, rain, wind speed, u and v wind, **boundary-layer height**, **ventilation index** (BLH × wind speed), cloud, solar radiation; 24 h summaries (mean BLH, night-time minimum BLH, ventilation, wind, total rain, humidity) | weather controls dispersion and washout |
| **Fires (FIRMS)** | 5 | fire counts within 100 and 300 km, fire radiative power, **upwind-weighted** fire count (all over the last 24 h), 72 h fire count | crop-residue burning |
| **Calendar and time** | 16 | hour, day of week, month and day of year as sine/cosine pairs; weekend; season; public holiday; Diwali day and ±3-day window; days from Diwali; lockdown flag; COVID phase | cycles and special events, all for the target hour |
| **Missing-data features** | 13 | 11 "was this pollutant missing" flags, valid PM2.5 hours in the last 24 h, hours since the last PM2.5 reading | missingness itself carries information (sensors fail during extreme events) |
| **Station** | 5 | latitude, longitude, station, city and state codes | location effects |

**Also in the file, but not forecast features:**
- **6 `abl_tgt_*` columns:** weather at the target hour. Only for an ablation, the "what if we had a perfect weather forecast" upper bound.
- **Alternative targets:** the next-24-hour mean PM2.5 and whether it is above 90 (CPCB's official 24-hour "Poor" definition).

**Leakage safeguards:**
- **No AQI:** `AQI` and `AQI_Bucket` are never loaded, because they are computed from the same-time pollutants.
- **Rolling windows look backwards only:** every window ends at *t*.
- **Only past readings of the target pollutant are used:** PM2.5 at *t* is 24 h before the target, so it counts as past data.
- **Weather is past-only in the forecast setup:** observed weather at the target time appears only in the clearly labelled ablation columns.
- **Training-period statistics only:** the seasonal profiles used for imputation come from 2015–2018 alone.

---

## 6. Missing values and imputation

After cleaning, pollutant readings still have gaps, measured as % of rows missing at hour *t*:

| Pollutant | Toluene | Benzene | NH3 | PM10 | SO2 | O3 | CO | NOx | NO | NO2 | PM2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| % missing | 42.9 | 38.9 | 36.2 | 32.1 | 16.3 | 14.9 | 14.2 | 11.0 | 7.7 | 6.5 | **5.2** |

Most gaps are **long outages**, not single missing hours.

We built **three versions of the table**, each with identical rows and targets:

| Version | How gaps are filled | Uses future data? |
|---|---|---|
| `ffill` (**main**) | carry the last reading forward for up to 6 h; longer gaps use the seasonal profile | no |
| `profile` | median for that station, month and hour of day from the **training years only** (2015–2018), with city-level and all-station fallbacks | no |
| `none` | gaps left empty, for models that handle missing values themselves | – |

The pollutant series are filled *first*, and the lags and rolling statistics are then computed
from the filled series, so all features stay consistent. The "was missing" flags are computed
**before** filling, so the model still knows which values were real. The targets are **never**
imputed.

**Comparison by masking.** We hid real readings from 2019–20 in artificial gaps of 1–72 hours and
measured how well each method recovered them:

| Gap length | PM2.5 error, `ffill` (µg/m³) | PM2.5 error, `profile` (µg/m³) | Linear interpolation (reference only) |
|---|---|---|---|
| 1 h | **11.2** | 35.6 | 6.8 |
| 6 h | **23.2** | 37.8 | 15.6 |
| 24 h | **34.7** | 38.5 | 26.9 |
| 72 h | **37.5** | 38.7 | 32.6 |

- **`ffill` is the best leak-free method** for all 11 pollutants at every gap length, so it is our main version.
- **Linear interpolation looks better but isn't allowed:** it uses the reading *after* the gap, which is the future at forecast time, i.e. leakage.

---

## 7. Sampling

The full table has **1,923,042 rows**. The brief allows a representative subset of at least 100,000
rows if it **preserves stations, seasons and years**. Our sample:
- **How it's drawn:** a random 13.0% from every **station × year × month** combination (stratified sampling, seed 42).
- **Result:** **250,004 rows**. All 107 stations, all 26 cities, every year and every month are present.
- **Representative:** the class balance and split sizes match the full table (see below).
- **Comparable across versions:** the sampled rows are **identical** in the `none`, `ffill` and `profile` versions.

**Excluded rows:**
- **No target:** hours with no PM2.5 reading 24 hours later have nothing to predict.
- **Warm-up:** each station's first 7 days, so every lag and rolling window is fully defined.
- **Out of range:** target times after 30 June 2020.

---

## 8. The final dataset (on GitHub)

### Main file

**`dataset/processed/station_hour_features_ffill_sample.parquet`**: 250,004 rows × 122 columns, no missing feature values.

| Split (by target time) | Period | Rows | Stations | Share "Poor" (> 90 µg/m³) |
|---|---|---|---|---|
| train | 2015 – 2018 | 109,889 | 74 | 33.0% |
| val | 2019 | 88,537 | 96 | 26.5% |
| test | Jan – Jun 2020 (includes the COVID lockdown) | 51,578 | 105 | 17.4% |

- **Splits are chronological,** so no future information leaks into training.
- **The test period includes the 2020 lockdown,** flagged by `is_lockdown`.
- **Target PM2.5 distribution:** median 52.7 µg/m³, mean 80.6, 95th percentile 251.5.

**Columns:**
- **6 identifiers:** `StationId`, `City`, `State`, `datetime` (forecast time *t*), `target_datetime` (*t* + 24 h), `split`.
- **4 targets:** `target_pm25_t24` and `target_poor_t24` are the main ones; `target_pm25_next24h_mean` and `target_poor_next24h` are alternatives.
- **106 forecast features.**
- **6 ablation-only columns** (`abl_tgt_*`).

The full list with descriptions is in [`dataset/processed/feature_dictionary_hourly.csv`](dataset/processed/feature_dictionary_hourly.csv).

```python
import pandas as pd

df = pd.read_parquet("dataset/processed/station_hour_features_ffill_sample.parquet")
fd = pd.read_csv("dataset/processed/feature_dictionary_hourly.csv")
features = fd[fd.use_in_forecast].feature.tolist()          # the 106 forecast features

train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
X_train, y_train = train[features], train["target_pm25_t24"]   # regression
c_train = train["target_poor_t24"]                               # classification
```

### Other files in the repository

| File | Rows | Purpose |
|---|---|---|
| `station_hour_features_profile_sample.parquet` | 250,004 | second imputation method, for the comparison the brief requires |
| `station_hour_features_none_sample.parquet` | 250,004 | gaps left in, for LightGBM/XGBoost native handling and for exploring missingness |
| `station_day_features.parquet` | 79,655 | daily alternative (next-day mean); under 100k rows, so for comparison only |
| `dataset/raw/` (gzipped) | – | all original source data, to rebuild everything |
| `dataset/metadata/` | – | station coordinates, ERA5 cell mapping, calendar, QC log |
| `reports/imputation_eval.csv` | – | full results of the masking comparison |

**The full 1.9-million-row tables are not in git** because of GitHub's file-size limit. To recreate
them from the raw data in the repo (about 5 minutes):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/data/06_build_hourly_features.py --impute ffill    # also: none, profile
.venv/bin/python scripts/data/07_complete_case.py                           # needs --impute none first
```

---

## 9. Known limitations

- **ERA5 is a reanalysis,** published about 5 days late. A real forecasting system would use weather observations or a weather forecast instead, so our setup is optimistic about weather information.
- **Coverage is uneven.** Delhi has 38 of 110 stations, and 32 stations only start in 2019–20, so **33 test stations have no training data**. Report results per city, and use leave-one-city-out validation for spatial generalisation.
- **FIRMS covers India only,** so fires just across the Pakistan border, which affect Amritsar and Delhi, are missed.
- **Meteorology is shared within a city:** the 38 Delhi stations use only 4 ERA5 cells.
- **The spike rule (R5) needs one hour of look-ahead** to confirm that a spike ended. It affects < 0.1% of readings and is documented as a minor cleaning-stage compromise.
