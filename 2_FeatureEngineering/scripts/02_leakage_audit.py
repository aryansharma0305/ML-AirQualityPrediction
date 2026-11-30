"""Step 2 (stage 2): leakage audit - automated checks plus the feature-group table the PDF asks for.

Check 1  Truncation test. Re-run the WHOLE pipeline (QC -> imputation -> features) on raw data cut at
         T = 2019-11-10 23:00 (mid stubble-burning/Diwali season) and compare with the full run. A feature
         that peeks past its issue time changes when the future is deleted; a causal one cannot.
Check 2  No candidate feature is a near-copy of the target (|Spearman| < 0.98 on training rows).
Check 3  Forbidden columns (AQI, AQI_Bucket, targets, target-hour weather, ids) are not features.
Check 4  Every feature's declared timing is <= t, except calendar attributes of the target hour.
Writes   results/leakage_checks.json, results/leakage_truncation.csv, results/leakage_audit.csv
"""
import json

import numpy as np
import pandas as pd

import features as FE
from features import C

CUTOFF = pd.Timestamp("2019-11-10 23:00")


def truncated_build():
    stations, calendar = C.load_stations(), C.load_calendar()
    raw = C.load_raw()
    raw = C.add_position(raw[raw.Datetime <= CUTOFF])
    qc_params = json.loads((C.RESULTS / "qc_params.json").read_text())
    imp_params = json.loads((C.RESULTS / "imputation_params.json").read_text())
    clean, _, _ = C.quality_control(raw, qc_params, stations, calendar)
    prep = C.add_targets(pd.concat([clean, C.impute(clean, stations, imp_params)], axis=1))
    # every row up to the cutoff itself (not only rows whose target is known): a feature that peeks
    # even one hour ahead must differ in the last hours before T
    rows = np.flatnonzero(((prep.pos >= C.WARMUP) & (prep.split != "beyond")).to_numpy())
    X = FE.build(prep, stations, FE.load_era5(CUTOFF), FE.load_fires(CUTOFF), calendar, rows)
    keys = prep.iloc[rows][["StationId", "Datetime", "target_pm25_t24"]].reset_index(drop=True).rename(columns={"Datetime": "datetime"})
    return pd.concat([keys, X, controls(prep).iloc[rows].reset_index(drop=True)], axis=1)


def controls(prep):
    """Positive controls: deliberately leaky columns built the same way in both runs. The test must flag them."""
    x = prep.pm25_filled.to_numpy().astype("float32")
    g = pd.Series(x).groupby(prep.StationId.to_numpy())
    return pd.DataFrame({"CONTROL_pm25_next_hour": C.lead(x, prep.StationId.to_numpy(), 1),
                         "CONTROL_pm25_centred_5h": g.transform(lambda s: s.rolling(5, center=True, min_periods=1).mean()).to_numpy()})


def main():
    cat = pd.read_csv(FE.RESULTS / "feature_catalogue.csv")
    feats = cat.feature.tolist()

    # ---------------------------------------------------------------- check 1: truncation
    trunc = truncated_build()
    full = pd.read_parquet(FE.DATA / "features_full.parquet", columns=["StationId", "datetime", "target_pm25_t24", *feats],
                           filters=[("datetime", "<=", CUTOFF)])
    prep_full = pd.read_parquet(C.DATA / "hourly_prepared.parquet", columns=["StationId", "Datetime", "pm25_filled"])
    ctrl = pd.concat([prep_full[["StationId", "Datetime"]].rename(columns={"Datetime": "datetime"}), controls(prep_full)], axis=1)
    full = full.merge(ctrl[ctrl.datetime <= CUTOFF], on=["StationId", "datetime"], how="left")
    del prep_full, ctrl
    m = trunc.merge(full, on=["StationId", "datetime"], suffixes=("_cut", "_full"), validate="one_to_one")
    rows = []
    for f in ["target_pm25_t24", *feats, "CONTROL_pm25_next_hour", "CONTROL_pm25_centred_5h"]:
        a, b = m[f + "_cut"].to_numpy("float64"), m[f + "_full"].to_numpy("float64")
        both = ~np.isnan(a) & ~np.isnan(b) if f == "target_pm25_t24" else np.ones(len(a), bool)
        diff = np.abs(a - b)[both]
        bad = (diff > 1e-3 + 1e-4 * np.abs(b[both])) | (np.isnan(a[both]) != np.isnan(b[both]))
        rows.append({"feature": f, "rows_compared": int(both.sum()), "rows_different": int(bad.sum()),
                     "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else np.nan})
    tr = pd.DataFrame(rows)
    tr.to_csv(FE.RESULTS / "leakage_truncation.csv", index=False)
    recent = m.datetime > CUTOFF - pd.Timedelta(hours=24)
    ctrl_rows = tr[tr.feature.str.startswith("CONTROL")]
    tr = tr[~tr.feature.str.startswith("CONTROL")]

    # ---------------------------------------------------------------- check 2: target proxies
    s = pd.read_parquet(FE.DATA / "features_sample.parquet")
    tr_rows = s[s.split == "train"]
    rho = tr_rows[feats].corrwith(tr_rows.target_pm25_t24, method="spearman").abs().sort_values(ascending=False)

    # ---------------------------------------------------------------- checks 3 and 4
    forbidden = {"AQI", "AQI_Bucket", "aqi", "aqi_bucket", "target_pm25_t24", "target_poor_t24", "target_datetime", "split",
                 "StationId", "City", "State", "stationid_code", "city_code", "state_code", "is_lockdown", "covid_phase",
                 *[f"abl_tgt_{c}" for c in FE.ABLATION]}
    future_timing = cat[cat.timing.str.contains(r"t\+") & (cat.group != "calendar")]

    checks = {
        "truncation_cutoff": str(CUTOFF),
        "truncation_rows_compared": int(len(m)),
        "truncation_rows_in_last_24h_before_cutoff": int(recent.sum()),
        "truncation_features_with_any_difference": tr.loc[tr.rows_different > 0, "feature"].tolist(),
        "truncation_passed": bool((tr.rows_different == 0).all()),
        "positive_controls_rows_flagged": dict(zip(ctrl_rows.feature, ctrl_rows.rows_different.astype(int))),
        "positive_controls_detected": bool((ctrl_rows.rows_different > 0).all()),
        "max_abs_spearman_with_target": {k: round(float(v), 4) for k, v in rho.head(5).items()},
        "target_proxy_passed": bool(rho.max() < 0.98),
        "forbidden_columns_in_features": sorted(forbidden & set(feats)),
        "forbidden_passed": not (forbidden & set(feats)),
        "future_timing_outside_calendar": future_timing.feature.tolist(),
        "timing_passed": future_timing.empty,
    }
    checks["all_passed"] = all(checks[k] for k in ("truncation_passed", "positive_controls_detected", "target_proxy_passed",
                                                   "forbidden_passed", "timing_passed"))
    (FE.RESULTS / "leakage_checks.json").write_text(json.dumps(checks, indent=2))

    # ---------------------------------------------------------------- audit table
    n = cat.groupby("group").feature.apply(list)
    audit = [
        ("Pollutants now (11)", n["pollutant_now"], "CPCB reading labelled t", "Yes", "Safe",
         "Observed at issue time. Gaps filled only with past/same-hour information (stage 1)."),
        ("Pollutant lags (14)", n["pollutant_lag"], "readings labelled t-1 ... t-168 h", "Yes", "Safe", "Strictly past values."),
        ("Rolling statistics (18)", n["pollutant_rolling"], "window (t-w, t], right-aligned", "Yes", "Safe",
         "Windows end at t inclusive; verified by the truncation test."),
        ("Trend and ratios (5)", n["pollutant_trend"], "t and earlier", "Yes", "Safe", "Arithmetic on safe columns."),
        ("Neighbour stations (5)", n["neighbour"], "other stations' readings labelled t", "Yes", "Safe",
         "Same-hour readings of OTHER stations are reported at t. The target station's own future is never used."),
        ("Missingness flags (14)", n["missingness"], "availability up to t", "Yes", "Safe",
         "Describe what was (not) received by t; computed before imputation."),
        ("Meteorology ERA5 (22)", n["meteorology"], "ERA5 valid time <= t", "Proxy", "Safe for this study (documented)",
         "Weather at/before issue time - never at the target time. ERA5 is a reanalysis released ~5 days late, so it "
         "stands in for station observations/NWP analysis at t. Operationally swap in IMD observations or GFS analysis."),
        ("Fires NASA FIRMS (6)", n["fire"], "detections with detection + 3 h <= t", "Yes", "Safe",
         "FIRMS near-real-time products are delivered within ~3 h of overpass; the 3 h latency is enforced."),
        ("Calendar of target hour (13)", n["calendar"], "date/time of t+24", "Yes", "Safe",
         "Hour, weekday, season and festival dates are known in advance."),
        ("Station location (2)", n["station"], "static metadata", "Yes", "Safe", "Fixed coordinates; no IDs are used as features."),
        ("AQI, AQI_Bucket", [], "computed from the same-hour sub-indices", "-", "EXCLUDED",
         "Deterministic function of PM2.5 and other pollutants - hands the model the answer. Dropped at load."),
        ("Target-hour weather abl_tgt_*", [f"abl_tgt_{c}" for c in FE.ABLATION], "ERA5 at t+24", "No", "EXCLUDED (ablation only)",
         "Observed weather at the target time is future information; kept only to measure a nowcast upper bound."),
        ("Lockdown / COVID phase", ["is_lockdown", "covid_phase"], "target-day policy", "Partly", "EXCLUDED",
         "Constant in training (never varies) so unlearnable; announcement timing is also uncertain. Kept for analysis/UI."),
        ("Station / city / state IDs", ["StationId", "City", "State"], "identifiers", "Yes", "EXCLUDED as features",
         "Kept as keys for grouping and leave-city-out validation; one-hot IDs do not generalise to new stations."),
        ("Targets", ["target_pm25_t24", "target_poor_t24"], "reading labelled t+24", "No", "LABEL", "Prediction targets only."),
    ]
    pd.DataFrame(audit, columns=["group", "columns", "information used", "available at t?", "verdict", "reason"]).assign(
        columns=lambda d: d["columns"].map(lambda c: ", ".join(c))).to_csv(FE.RESULTS / "leakage_audit.csv", index=False)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
