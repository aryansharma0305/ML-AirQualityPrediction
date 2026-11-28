# Data review against the six-page problem statement

## Decision

**Proceed with EDA and provisional feature selection; do not use the current table to claim a deployable 24-hour forecast.** The dataset is large, real, correctly keyed and well documented, but several source-time availability rules in the PDF are not met. The outputs here are exploratory until the full feature table is rebuilt from raw data with the fixes below. No existing repository file was changed.

## How the data was assembled

1. CPCB station-level hourly pollutant data (2,589,083 raw records, 110 stations) is put on a complete station-hour grid in Indian Standard Time. `scripts/data/qc.py` replaces suspect sensor readings with missing values using negative, zero-placeholder, station-fault, stuck-sensor, isolated-spike and saturation checks. Xylene is excluded from the forecast table due to heavy missingness.
2. Station coordinates are matched from data.gov.in, with OpenStreetMap geocoding for remaining stations. Each station is assigned to the nearest 0.25-degree ERA5 cell. The 39 Open-Meteo ERA5 CSVs are joined to CPCB by cell and hour; UTC weather is shifted six hours to identify the latest weather hour at each IST issue hour.
3. Six NASA FIRMS VIIRS annual files supply 3,449,698 raw fire detections. Fire records are time-aligned to the next full IST hour, spatially counted within 100/300 km, weighted by FRP and wind direction, then aggregated over trailing 24/72 hours.
4. The calendar contributes target-day holiday, Diwali, lockdown and cyclic time features. All these dates are known at issue time. `scripts/data/06_build_hourly_features.py` adds station-group lags and rolling pollutant/weather values, 13 missingness features, location encodings and four target columns.
5. Rows lacking a measured PM2.5 target at `t+24`, station warm-up rows, and targets after June 2020 are excluded. The 1.923-million-row full table is sampled within station × target year × month to 250,004 aligned rows. Three versions differ only in pollutant imputation (`none`, seasonal `profile`, and 6-hour forward fill followed by profile).

The three independent raw sources are audited in `source_summary.json`; their existing join is documented in `DATASET_CREATION.md` and the source script. The `none`, `ffill` and `profile` files are *three versions of the same joined dataset*, not three independent sources.

## What passed

| PDF requirement | Finding |
|---|---|
| Real monitoring/scientific sources | CPCB, ERA5 and NASA FIRMS are appropriate; calendar is a fourth context source. |
| At least 100,000 rows and 50+ features | The sample has 250,004 rows, 106 forecast features, 107 stations and 26 cities. |
| Justified representative sampling | Station × year × month sampling keeps the stations, years and seasons represented. |
| Explicit target and horizon | Measured PM2.5 at exactly `t+24` and `>90 µg/m³` classification label. Every sampled row has the exact 24-hour offset and the label matches the target. |
| Chronological split | Target years 2015–18 train, 2019 validation and 2020 test. No duplicate station-hours were found. |
| Missingness and imputation comparison | Unfilled, profile and forward-fill-plus-profile versions have identical keys and targets. The original masking experiment favors the latter among the two causal methods tested. |

## Issues that block a real forecast claim

| Severity | Evidence and consequence | Required correction in a later source rebuild |
|---|---|---|
| **Blocking** | `load_era5()` uses archived ERA5 reanalysis as `met_*` at issue time `t`. Shifting the timestamp ensures the weather hour precedes `t`, but does not make the published reanalysis available at `t`. Fire upwind features also use this weather. The PDF requires availability at forecast time. | Use a timestamped operational weather feed or forecasts issued by `t`; alternatively remove ERA5-dependent columns and state the narrower task. |
| **Blocking** | QC rule R5 checks the *next* hour before deciding whether the reading at `t` is a spike. A model issued at `t` cannot know that result. | Use a causal QC rule or delay forecasts and redefine the issue time. Rebuild all affected lags and rolling values. |
| **Important** | Seasonal imputation profiles for training rows use medians from all of 2015–18. A 2015 row can be filled using later training years. That gives look-ahead within the training period, although validation and test use the past training period. | Fit expanding or rolling historical profiles for each training date, with only observations available by that issue time; fit validation/test profiles from prior dates only. |
| **Important** | 33 test stations have no training rows; class prevalence changes from 33.0% in train to 17.4% in test. A single pooled test score will mix temporal and new-station generalisation. | Report known versus unseen station results and leave-one-city-out evaluation; use PR-AUC, precision, recall, F1, plus error in extreme PM2.5 percentiles. |
| **Context** | Lockdown phase is joined by the target calendar day. A target-day restriction is only known at `t` if the government had announced it by then. | Check historical announcement dates before treating `is_lockdown` and `covid_phase_code` as operational forecast inputs. |
| **Limitation** | The original gap-masking experiment hides blocks inside already-observed runs. It may not represent long actual outages or station-specific failure patterns. | Evaluate imputation on masks matching empirical gap lengths by station, year and pollutant. |

## Leakage guardrail by column group

| Group | Use in a 24-hour forecast? | Reason |
|---|---|---|
| `target_*`, `target_datetime`, `split` | No | Labels and evaluation metadata. Keep only as targets/keys. |
| `abl_tgt_*` | No | Observed ERA5 at `t+24`; ablation upper bound only. Excluded from the 106 forecast list and both model matrices. |
| Current pollutant `*_t0`, lagged pollutant and rolling pollutant | Conditional | All refer to `t` or before and are valid relative to the target. R5 QC and training-period imputation must be corrected first. |
| `met_*` and fire upwind | No, as currently built | ERA5 is a delayed reanalysis. Other fire counts use observed detections at or before `t`, but operational FIRMS availability latency also needs verification. |
| Other fire counts/FRP | Conditional | Detection time is before `t`; confirm when FIRMS detections were actually published. |
| Calendar and location | Mostly | Festival dates and station position are known at `t`; lockdown indicators require announcement-time verification. |
| Missingness indicators | Conditional | They describe available readings at `t` but inherit R5 QC timing. |

## Preprocessing choices in this folder

- `scripts/audit.py` checks 250,004 rows, 106 forecast features, key uniqueness, 24-hour alignment, target labels, split years and variant comparability. Results are in `audit_results.json`.
- `scripts/source_audit.py` counts CPCB, ERA5 and FIRMS raw source records without changing them.
- `scripts/eda.py` compares missingness by station, month and year; creates seasonal, hourly and class-balance plots; and generates YData Profiling and AutoViz reports from bounded random samples. Automated reports describe samples; CSV summaries use all 250,004 rows.
- `scripts/preprocess.py` uses the original `ffill` variant, whose 11 pollutants were filled for at most six hours before a training-period seasonal profile fallback. The unfilled and profile-only variants are retained for comparison. It writes a separate table retaining **all 106 source forecast features** and an exploratory matrix with those features plus one-hot station, city, state, season and COVID phase columns. It fits standard scaling on training rows only. No target is scaled or imputed.
- Outlier fences use training-only 0.1% and 99.9% quantiles. `outlier_count` and `outlier_any` flag unusual inputs; no pollutant target or genuine high event is removed. This preserves the PDF's emphasis on extreme episodes.
- The class imbalance is reported by split and a training-only positive class weight is recorded. Resampling is deliberately deferred to the later model training stage so validation and test distributions remain real.

## Reproduce

Run from the repository root with Python 3.13 and `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `seaborn`, `ydata-profiling`, `autoviz`, `setuptools<81`, and `ipython` installed:

```powershell
python '1_preprocesssinng and EDA/scripts/source_audit.py'
python '1_preprocesssinng and EDA/scripts/audit.py'
python '1_preprocesssinng and EDA/scripts/eda.py'
python '1_preprocesssinng and EDA/scripts/preprocess.py'
python '2_FeatureEngineering/scripts/select_features.py'
```

