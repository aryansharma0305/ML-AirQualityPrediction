# Dataset — Air Quality Prediction (India, 2015–2020)

Everything under `raw/` is as downloaded, never edited. The large CSVs are gzipped (`.csv.gz`)
to fit GitHub's limits, and pandas and the scripts read them directly. Anything derived goes in
`interim/` (cleaned or intermediate data) or `processed/` (model-ready feature tables). `metadata/`
holds small hand-checked lookup tables, QC logs and the release manifest. Small result tables go
in `reports/` at the repo root.

## Getting the data

| Where | What |
|---|---|
| **In git** (a plain `git clone`) | `raw/` (gzipped), `metadata/`, the three **250k-row samples**, the feature dictionaries, the daily table (parquet) |
| **GitHub Release `data-v1`** | full hourly tables (`_ffill`, `_profile`, `_none`, `_complete`, ~300 MB each), daily CSV, `interim/` files |

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/data/fetch_release_data.py          # all release files, checksum-verified
.venv/bin/python scripts/data/fetch_release_data.py ffill    # or just the main table
```

Each release file's size and SHA-256 are in `metadata/release_assets.csv`. Alternatively, rebuild
everything from `raw/` with scripts 05–08 (about 5 minutes; `qc.py` runs automatically).
After rebuilding, refresh the manifest with `fetch_release_data.py --write-manifest`.

Re-create everything with the scripts in `scripts/data/`. Run them from the repo root with `.venv/bin/python`:

| Step | Script | Produces |
|---|---|---|
| 1 | `01_download_cpcb_firms.py` | `raw/cpcb_kaggle/`, `raw/firms_viirs/` |
| 2 | `02_station_coords.py` | `raw/station_coords_datagov/`, `metadata/stations_with_coords.csv` |
| 3 | `03_era5_meteorology.py` | `raw/era5_openmeteo/`, `metadata/station_era5_cell.csv` |
| 4 | `04_calendar.py` | `metadata/calendar_india.csv` |
| – | `qc.py` (run automatically by 05/06/08) | `interim/station_hour_clean.parquet`, `metadata/qc_summary.csv` |
| 5 | `05_build_features.py` | daily table (alternative): `processed/station_day_features.{parquet,csv}`, `processed/feature_dictionary.csv` |
| 6 | `06_build_hourly_features.py --impute {none,ffill,profile}` | **main hourly tables:** `processed/station_hour_features_<m>.parquet` and `_<m>_sample.parquet`; `processed/feature_dictionary_hourly.csv` (written by `none`) |
| 7 | `07_complete_case.py` | `processed/station_hour_features_complete.parquet`, `processed/feature_dictionary_complete.csv` |
| 8 | `08_imputation_eval.py` | `reports/imputation_eval.csv` |

## Which table to use

| File | Rows | Stations / cities | Forecast features | Missing values | Use it for |
|---|---|---|---|---|---|
| `station_hour_features_ffill.parquet` | 1,923,042 | 107 / 26 | 106 | none | **Main experiment.** Best imputation in the masking test (below) |
| `station_hour_features_profile.parquet` | 1,923,042 | 107 / 26 | 106 | none | Second imputation strategy, for the comparison |
| `station_hour_features_none.parquet` | 1,923,042 | 107 / 26 | 106 | kept | Models with native NaN support (LightGBM / XGBoost / HistGradientBoosting); missingness EDA |
| `…_{none,ffill,profile}_sample.parquet` | 250,004 | 107 / 26 | 106 | as above | Fast development. The **same rows** in all three |
| `station_hour_features_complete.parquet` | 470,277 | 57 / 16 | 94 | none | Secondary experiment: complete rows only, no imputation |
| `station_day_features.parquet` | 79,655 | 107 / 26 | 90 | kept | Daily alternative. **Under the 100k minimum**; comparison only |

All three hourly variants contain identical rows and identical targets. Only the way pollutant gaps
are filled differs, so model results are directly comparable.

## Preparation pipeline

### 1. Faulty-reading cleaning (`qc.py` → `metadata/qc_summary.csv`)

The Kaggle file has already been partly cleaned: there are no negative values, and most gases are
clipped at 500 (SO2 at 200, PM at 1000). Six rules are applied in order. A flagged reading becomes
NaN; nothing is interpolated at this stage.

| Rule | What it catches | Readings removed |
|---|---|---|
| R1 negative | value < 0 | 0 (none in this release) |
| R2 placeholder zero | exact 0.0. Real analysers never read exactly 0: PM, NO, NO2, NH3, SO2 and O3 have no zeros at all. Zeros appear only in CO, NOx and BTX, in long blocks at specific stations | CO 181,502 · NOx 117,924 · Benzene 392,342 · Toluene 312,987 · Xylene 208,359 |
| R3 station fault | **GJ001 CO**: median 8.7 mg/m³ vs ≤ 2 at every other station, 99th percentile 242 mg/m³, and the source of *all* CO > 50 in the dataset → unit or instrument fault. **DL028 O3**: median ~200 µg/m³ vs 14–57 at other Delhi stations, and it peaks at night. Ozone is photochemical and should peak mid-afternoon → analyser fault | CO 31,562 · O3 33,689 |
| R4 stuck sensor | the same value for ≥ 12 consecutive hours, flagged from the 12th hour onward. This only looks backwards, so it could run in real time | 0.1–0.2% of PM/NO2/O3/SO2/CO; 1–3% of NOx/BTX |
| R5 isolated spike | x > 4 × median of the previous 24 h, exceeding it by more than half the pollutant's 2015–18 99th percentile, **and** back below 1.5 × median the next hour | PM2.5 469 · PM10 187 · all pollutants < 0.1% |
| R6 saturation with no build-up | PM at the instrument limit (≥ 999.99) when the median of the previous 24 h is < 150 µg/m³: a jump from clean air straight to the cap. This only looks backwards | PM2.5 341 · PM10 141 |

**How genuine episodes are protected (for the viva):**
- **R5 checks that the spike ended.** A rule that only looks backwards would remove 766 PM2.5 hours inside Diwali windows. Requiring the next hour to fall back removes 8. Confirming a spike needs one hour of look-ahead, which is acceptable for a one-off archive QC step and affects < 0.1% of readings.
- **Saturation during real episodes is kept.** 273 saturated PM2.5 readings that follow a genuine build-up are left in.
- **PM2.5 > PM10 is only reported.** It happens in 0.4% of hours; the two come from separate instruments, so nothing is removed.

### 2. Xylene dropped

Xylene is 78% missing, and 40% of the remaining readings are placeholder zeros. Keeping it would
also cut the complete-case rows by about 400k. It is kept in the cleaned interim file for EDA, but
not used as a feature.

### 3. Imputation (`06 --impute`), compared in `08_imputation_eval.py`

The targets and all 13 `missingness` features are computed from the cleaned series **before**
imputation. Then the 11 pollutant series are filled, and the lags and rolling windows are
recomputed from the filled series, so they stay consistent with each other.

| Variant | Method | Look-ahead |
|---|---|---|
| `ffill` | carry the last reading forward for up to 6 h within the station; longer gaps use the seasonal profile | none |
| `profile` | median for station × month × hour over the **training period 2015–2018**; fallback city × month × hour, then all stations | none: training statistics only |
| `none` | NaN kept | – |

Linear interpolation is deliberately **not** used. It fills a gap using the next reading, which is
in the future at forecast time.

**Masking test** (`reports/imputation_eval.csv`): real readings from 2019–20 are hidden in gaps of
1–72 h, using 3,000 gaps per pollutant and gap length, and each method's fill is compared with the truth.

| Gap | PM2.5 MAE (µg/m³): ffill + profile | profile only | interpolation (leaky, reference) |
|---|---|---|---|
| 1 h | **11.2** | 35.6 | 6.8 |
| 6 h | **23.2** | 37.8 | 15.6 |
| 24 h | **34.7** | 38.5 | 26.9 |
| 72 h | **37.5** | 38.7 | 32.6 |

Forward-fill plus profile is the best leak-free method for **all 11 pollutants at every gap length**.
Interpolation is more accurate only because it uses the future. Most real gaps are long outages:
forward-fill closes only 4–15% of the missing hours, and the profile fills the rest.

### 4. Warm-up and sampling

- **Warm-up.** The first 168 h of every station are excluded, so every lag (up to 144 h) and rolling window (up to 168 h) is defined.
- **Sample.** The `_sample` files take 13.0% of every **station × year × month** cell, using seed 42 and drawing on the row keys only. That preserves every station, season and year, as the brief requires. The split proportions and "Poor" rates match the full table, and the rows are identical across the three variants.

## Hourly tables: `processed/station_hour_features_<m>.parquet`

One row per **station × issue hour t** (IST). Every forecast feature uses data observed at or before t.

| Target | Definition |
|---|---|
| `target_pm25_t24` (primary, regression) | PM2.5 at t+24 h (cleaned, never imputed) |
| `target_poor_t24` (primary, classification) | `target_pm25_t24` > 90 µg/m³ |
| `target_pm25_next24h_mean` (alternative) | mean PM2.5 over t+1 … t+24 (at least 16 valid hours) |
| `target_poor_next24h` (alternative) | that mean > 90, the actual CPCB 24-h "Poor" definition |

| Split (by target time) | Full rows | Sample rows | Stations | `target_poor_t24` rate |
|---|---|---|---|---|
| train: 2015–2018 | 845,128 | 109,889 | 74 | 33.0% |
| val: 2019 | 681,155 | 88,537 | 96 | 26.6% |
| test: 2020-01-01 → 2020-06-30 (lockdown flagged) | 396,759 | 51,578 | 105 | 17.3% |

33 of the 105 test stations have no training rows (stations added in 2019–20). Their scores measure
generalisation to new stations; keep this in mind alongside the leave-one-city-out experiment.

**Leakage audit, 106 forecast features plus 6 ablation-only columns:**

| Group | # | Content | Leakage status |
|---|---|---|---|
| pollutant_now | 11 | the 11 pollutants at t (no Xylene) | Safe: 24 h before the target |
| lagged_pollutant | 17 | PM2.5 at t-1, 2, 3, 6, 12, 24, 144 h (t-144 = same hour one week before the target); PM10 at 1, 24, 144 h; NO2, CO and O3 at 1 and 24 h; Δ PM2.5 | Safe |
| rolling_pollutant | 21 | PM2.5 and PM10 mean/max/std over 6, 24 and 72 h ending at t; PM2.5 168 h mean; NO2 and CO 24 h means | Safe: windows end at t (inclusive) |
| meteorology_era5 | 18 | 12 ERA5 variables at t, plus 24 h mean/min/sum of BLH, ventilation, wind, rain and RH | Safe in time. ERA5 is a reanalysis (published ~5 days late); in real use, swap in observations or a weather forecast |
| fire_firms | 5 | counts within 100 and 300 km, FRP sum, upwind-weighted count (wind at the detection hour), all over the 24 h ending at t; 72 h count | Safe: a detection counts from the hour after it was made |
| calendar_time | 16 | hour, day-of-week, month and day-of-year as sin/cos pairs; weekend; season; holiday; Diwali; lockdown, all for the **target** hour | Safe: known in advance |
| missingness | 13 | valid PM2.5 hours in the last 24 h, hours since the last PM2.5, 11 is-missing flags (before imputation) | Safe |
| station | 5 | lat, lon, station/city/state codes | Static |
| ablation_nowcast | 6 | `abl_tgt_*`: ERA5 at the target hour | **Not a forecast feature**: perfect-forecast upper bound only |
| imputation | – | `profile` medians use only 2015–2018; `ffill` uses only earlier readings | Safe |
| QC | – | R5 uses the next hour to confirm a spike, on < 0.1% of readings | Minor, documented |
| AQI, AQI_Bucket | – | never loaded | Excluded: computed from same-period sub-indices |

**Checks run against the raw and cleaned files (20,000 random rows):**
- **Targets:** they equal the cleaned PM2.5 at t+24.
- **Pollutant columns:** the value at t, lags, 24 h rolling mean and next-24 h mean all match.
- **ERA5:** values equal the cell's ERA5 at UTC t − 6 h.
- **FIRMS:** counts match detections in (t − 24 h, t].
- **Imputation:**
  - The imputed variants never change an observed reading.
  - Lags in the imputed variants are consistent: `pm25_lag1h(t)` equals `pm25_t0(t−1)`.
  - All three variants have identical keys and targets.
- **Daily cycle:** PM2.5 by hour peaks at night (~96 µg/m³ at 23–00 h) and bottoms out at 16–17 h (~58). This confirms the CPCB timestamps are IST.

## Complete-case table: `processed/station_hour_features_complete.parquet`

This table holds the rows of the `none` table with no missing forecast feature. **470,277 rows · 57 stations · 16 cities · 94 features**
(12 columns that are always 0 under this filter are dropped: the is-missing flags and `hours_since_pm25`).

| Split | Rows | Stations | Cities | "Poor" rate |
|---|---|---|---|---|
| train | 177,671 | 42 | 9 | 31.4% |
| val | 197,575 | 46 | 11 | 28.5% |
| test | 95,031 | 53 | 14 | 23.3% |

**Cities (stations · rows):** Delhi (24 · 278,669), Hyderabad (5 · 58,009), Kolkata (7 · 41,743), Bengaluru (4 · 32,923),
Jaipur (3 · 21,484), Visakhapatnam (1 · 12,321), Amaravati (1 · 7,916), Amritsar (1 · 7,033), Chandigarh (1 · 3,926),
Patna (4 · 2,271), Shillong (1 · 1,489), Gurugram (1 · 1,478), Coimbatore (1 · 634), Aizawl (1 · 374), Chennai (1 · 5), Talcher (1 · 2).

**Caveats:**
- **It does not preserve all stations,** so it is a secondary experiment ("complete-case vs imputed"), not the main table.
- **Delhi is 59% of the rows.**
- **6 test cities have no training rows:** Aizawl, Chandigarh, Chennai, Gurugram, Patna and Shillong.

## Daily table (alternative): `processed/station_day_features.parquet`

One row per **station × day D**; the forecast is issued at the end of day D for the **mean PM2.5 on
D+1** (at least 16 valid hours). It uses the same cleaned data, no Xylene, NaNs kept, and 90 forecast features.
**79,655 rows**, which is under the brief's 100,000-record minimum, because only ~86k station-days have any
next-day PM2.5. Kept for comparison only. Splits: train 34,819 · val 28,299 · test 16,537.

## Folder layout

```
dataset/
├── raw/
│   ├── cpcb_kaggle/              # PRIMARY: CPCB station + city files (Kaggle, v12)
│   │   ├── station_hour.csv.gz   #   2,589,083 rows · 110 stations · 26 cities · 2015-01-01 → 2020-07-01
│   │   ├── station_day.csv       #     108,035 rows
│   │   ├── stations.csv          #   230 stations (StationId, name, city, state, status) — no lat/lon
│   │   ├── city_hour.csv.gz      #   city-level: NOT to be used as primary source (brief)
│   │   └── city_day.csv
│   ├── firms_viirs/              # NASA FIRMS VIIRS S-NPP 375 m active fires, India, one CSV per year
│   │   └── viirs-snpp_{2015..2020}_India.csv.gz   # 3,449,698 detections total
│   ├── era5_openmeteo/           # ERA5 hourly reanalysis, one CSV per 0.25° grid cell (UTC)
│   │   └── era5_<lat>_<lon>.csv.gz  #   39 cells cover all 110 stations
│   └── station_coords_datagov/   # cached data.gov.in CPCB live station list (lat/lon)
├── metadata/
│   ├── stations_with_coords.csv        # 110 stations + lat/lon + match_method
│   ├── station_coord_overrides.csv     # 15 stations geocoded manually (Nominatim / OSM)
│   ├── station_era5_cell.csv           # StationId → ERA5 grid cell → file name
│   ├── calendar_india.csv              # daily: holidays, Diwali window, COVID lockdown phases
│   ├── qc_summary.csv                  # readings removed per QC rule × pollutant
│   └── release_assets.csv              # files in the GitHub Release: size + SHA-256
├── interim/                      # (GitHub Release)
│   ├── station_hour_clean.parquet      # QC-cleaned complete hourly grid (all 12 pollutants, IST)
│   ├── era5_cell_day.parquet           # daily ERA5 per grid cell (daily table)
│   └── firms_station_day.parquet       # daily fire features per station (daily table)
└── processed/                    # samples + dictionaries + daily parquet in git; full tables in the Release
```

## Sources and licences

| Source | What | Licence / terms | Access |
|---|---|---|---|
| [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india), Kaggle, v12 | CPCB CAAQMS hourly + daily pollutants: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene, AQI, AQI_Bucket | Kaggle dataset; underlying data from CPCB (Govt. of India, public) | `kagglehub` |
| [ERA5 hourly single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) via [Open-Meteo Historical API](https://open-meteo.com/en/docs/historical-weather-api) (`models=era5`) | t2m, d2m, sp, tp, 10 m wind speed/direction, boundary layer height, cloud cover, shortwave radiation | CC BY 4.0. Credit "Contains modified Copernicus Climate Change Service information"; Open-Meteo data CC BY 4.0 | no key |
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/country/) VIIRS S-NPP 375 m (country yearly files) | Active-fire detections: lat/lon, date/time, FRP, confidence, day/night, type | NASA open data (credit LANCE FIRMS / NASA) | no login |
| [data.gov.in – Real time AQI](https://www.data.gov.in/resource/real-time-air-quality-index-various-locations) | Station lat/lon (95 of 110 stations matched by exact name) | Govt. Open Data Licence – India | public sample key |
| [OpenStreetMap Nominatim](https://nominatim.openstreetmap.org/) | Locality geocodes for 15 stations no longer in the live feed | ODbL | 1 req/s |
| `holidays` Python package + hard-coded Diwali + MHA lockdown orders | Calendar flags | MIT | – |

**Not downloaded (needs manual action):**
- **Princeton CPCB 2015–2019** (backup / cross-check), DOI [10.34770/60j3-yp02](https://doi.org/10.34770/60j3-yp02), CC BY 4.0. The Data Commons site
  sits behind a "verify you are human" check, so download it in a browser and put the files in
  `raw/cpcb_princeton/`. Companion paper: Sharma & Mauzerall (2022), *Aerosol Air Qual. Res.* 22, 210204.
- **Sentinel-5P tropospheric NO2** (optional, mid-2018 onward): needs a Google Earth Engine account.

## Alignment notes (for the report / viva)

- **Time zones.** CPCB timestamps are **IST (UTC+5:30)**; ERA5 and FIRMS are **UTC**. ERA5 hour hh:00 UTC
  is hh:30 IST, so the latest ERA5 value at or before CPCB hour t is the one from UTC t − 6 h. A FIRMS
  detection counts from the first full IST hour after it was made.
- **Station → ERA5 cell.** Nearest 0.25° grid point (`round(x*4)/4`), the same snapping Open-Meteo does.
  `metadata/station_era5_cell.csv` records it; each ERA5 file also stores the API-returned `grid_lat/grid_lon`.
  The 38 Delhi stations fall into only 4 cells, so meteorology is largely shared within a city.
- **Station coordinates.** `match_method = exact` (95 stations): exact normalised name match to the CPCB
  live list. `manual` (15): stations renamed or decommissioned since 2020, geocoded to their locality.
  Accuracy of ~1–2 km is well within one ERA5 cell (~27 km), but MH005 and MH013 are locality centroids.
  Fuzzy name matching was tried and rejected: every fuzzy match was a different station.
- **FIRMS.** Only `type == 0` (presumed vegetation fire) with nominal or high confidence is used
  (2,493,449 of 3,449,698 detections). Industrial hot spots (`type 2`) and offshore flares (`type 3`) are excluded.
- **Units.** ERA5: °C, hPa, mm, m/s, m, %, W/m². CPCB: µg/m³ except CO (mg/m³).

## Raw coverage (`station_hour.csv`, before cleaning)

| Column | % missing |   | Column | % missing |
|---|---|---|---|---|
| PM2.5 | 25.0 | | SO2 | 28.7 |
| PM10 | 43.2 | | O3 | 28.0 |
| NO | 21.4 | | NH3 | 47.8 |
| NO2 | 20.4 | | Benzene | 33.3 |
| NOx | 19.0 | | Toluene | 40.3 |
| CO | 19.3 | | Xylene | 80.1 |

Year each station first reports: 2015 → 25 · 2016 → 4 · 2017 → 21 · 2018 → 28 · 2019 → 24 · 2020 → 8.
**32 stations have no data in the 2015–2018 training window.**
