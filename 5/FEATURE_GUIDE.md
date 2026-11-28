# Preparing a prediction snapshot

Download the CSV template for your selected station from the app. Supply exactly one row in **raw physical units**, not standardized numbers. The backend applies the frozen training transform and requires every field; it will not make up missing history.

- `StationId`: one of the supported stations. Select the same station in the sidebar.
- `issue_datetime`: the forecast issue hour, as `YYYY-MM-DD HH:00:00` in IST. It cannot be in the future.
- `observed_through`: latest observation timestamp used in the snapshot, at or before the issue hour.
- `pm25_*` and `pm10_*`: concentration in µg/m³. `t0` is the current observation; `lagKh` refers to exactly K hours before issue. Rolling means, maxima and sample standard deviations use complete hourly-grid windows ending at issue, as in the original feature builder. The 168-hour mean needs seven days of history. Use the same missing-data conventions as training, while retaining measurement provenance.
- `met_*`: issue-time or trailing-period weather, **not target-time weather forecasts**. Temperature/dewpoint are °C, pressure is hPa, cloud is percent, precipitation is mm, boundary-layer height is metres and ventilation is m²/s. See the downloadable feature dictionary for each window.
- `fire_*`: recent counts, radiative-power sums or wind-weighted exposures matching the original 100/300 km and 24/72 hour definitions. A missing feed is not automatically zero fires.
- `is_missing_*_t0`: 0/1 flags from the original measurement status, before filling.
- `days_from_diwali`: target calendar date minus that year's verified Diwali date, in days. The app derives the ±3-day window and the time-cycle features.

Station coordinates and category codes are recreated from the chosen station. Season and month/day-of-year cycles are recreated for issue time plus 24 hours. Do not upload target PM2.5, AQI or future observations as predictors; extra target columns are ignored by the inference contract.

Exact feature descriptions are in `artifacts/feature_guide.csv`. The historical example is a test fixture from 2020. Replacing its date does not turn it into a current observation. This app accepts engineered snapshots; it does not automatically collect or construct a seven-day live sensor history.
