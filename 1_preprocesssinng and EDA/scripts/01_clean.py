"""Step 1: raw audit + causal faulty-reading QC.

Reads   dataset/raw/cpcb_kaggle/station_hour.csv.gz, dataset/metadata/*.csv
Writes  data/hourly_clean.parquet   complete station-hour grid, QC'd, NaN = missing (not imputed)
        data/qc_codes.parquet       per-reading QC rule code (0 = kept)
        results/dataset_overview.json, results/pollutant_summary.csv, results/station_inventory.csv,
        results/qc_summary.csv, results/qc_params.json
"""
import numpy as np
import pandas as pd

import common as C


def main():
    C.DATA.mkdir(exist_ok=True)
    C.RESULTS.mkdir(exist_ok=True)
    stations, calendar = C.load_stations(), C.load_calendar()
    raw = C.load_raw(keep_dropped=True)
    src = pd.read_csv(C.RAW / "cpcb_kaggle" / "station_hour.csv.gz", usecols=["StationId", "Datetime"], parse_dates=["Datetime"])

    # ---- overview: what the raw file is
    gaps = src.sort_values(["StationId", "Datetime"]).groupby("StationId").Datetime.diff().dropna()
    both = raw.AQI.notna() & raw.pm25.notna()
    overview = {
        "source": "CPCB station-level hourly data (Kaggle 'Air Quality Data in India 2015-2020')",
        "raw_rows": len(src), "stations": int(src.StationId.nunique()),
        "cities": int(stations.City.nunique()), "states": int(stations.State.nunique()),
        "first_timestamp": str(src.Datetime.min()), "last_timestamp": str(src.Datetime.max()),
        "timezone": "IST (Asia/Kolkata), hourly averages",
        "sampling_interval_hours": float(gaps.dt.total_seconds().div(3600).median()),
        "rows_with_non_hourly_spacing": int((gaps != pd.Timedelta("1h")).sum()),
        "duplicate_station_hours": int(src.duplicated(["StationId", "Datetime"]).sum()),
        "non_round_timestamps": int((src.Datetime.dt.minute != 0).sum()),
        "grid_rows_after_completion": len(raw),
        "raw_columns": ["StationId", "Datetime", *C.POLLUTANTS, "Xylene", "AQI", "AQI_Bucket"],
        "dropped_columns": C.RAW_DROPPED,
        "aqi_vs_same_hour_pm25_spearman": round(float(raw.loc[both, ["AQI", "pm25"]].corr("spearman").iloc[0, 1]), 3),
    }

    # ---- per-pollutant raw summary (units, coverage, implausible values)
    rows = []
    for p in C.P:
        v = raw[p]
        rows.append({"pollutant": C.LABEL[p], "column": p, "unit": C.UNITS[p], "valid_pct": round(100 * v.notna().mean(), 1),
                     "negative": int((v < 0).sum()), "exact_zero": int((v == 0).sum()),
                     "median": round(float(v[v > 0].median()), 2), "p99": round(float(v[v > 0].quantile(.99)), 1),
                     "max": round(float(v.max()), 1),
                     "stations_measuring": int((raw.groupby("StationId")[p].apply(lambda s: s.notna().mean()) > 0.05).sum())})
    pd.DataFrame(rows).to_csv(C.RESULTS / "pollutant_summary.csv", index=False)

    # ---- QC
    h = raw.drop(columns=["AQI", "AQI_Bucket", "Xylene"])
    params = C.fit_qc_params(h)
    clean, codes, summary = C.quality_control(h, params, stations, calendar)
    C.save_json(params, C.RESULTS / "qc_params.json")
    summary.to_csv(C.RESULTS / "qc_summary.csv", index=False)
    clean.to_parquet(C.DATA / "hourly_clean.parquet", index=False)
    codes.assign(StationId=clean.StationId.to_numpy(), Datetime=clean.Datetime.to_numpy()).to_parquet(C.DATA / "qc_codes.parquet", index=False)

    # ---- station inventory
    inv = clean.groupby("StationId").agg(first=("Datetime", "min"), last=("Datetime", "max"), hours=("Datetime", "size"),
                                         pm25_valid_pct=("pm25", lambda s: round(100 * s.notna().mean(), 1)))
    measured = clean.groupby("StationId")[C.P].apply(lambda d: (d.notna().mean() > 0.05)).sum(1).rename("pollutants_measured")
    inv = stations.set_index("StationId").join(inv).join(measured).reset_index()
    inv.to_csv(C.RESULTS / "station_inventory.csv", index=False)
    overview["qc_readings_removed"] = int(summary.loc[summary.rule.str.startswith("R"), "removed"].sum())
    C.save_json(overview, C.RESULTS / "dataset_overview.json")
    print(summary.loc[summary.rule.str.startswith("R")].pivot_table(index="rule", columns="pollutant", values="removed", aggfunc="sum")
          .fillna(0).astype(int)[C.P].to_string())
    print(f"clean grid: {len(clean):,} rows, {clean.StationId.nunique()} stations")


if __name__ == "__main__":
    main()
