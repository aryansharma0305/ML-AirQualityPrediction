"""Summarise the three independent raw scientific sources without changing them."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1] / "results"
RAW = ROOT / "dataset" / "raw"


def count_csv(path, date_col=None, station_col=None):
    rows, stations, earliest, latest = 0, set(), None, None
    cols = [c for c in (date_col, station_col) if c]
    for chunk in pd.read_csv(path, usecols=cols, chunksize=200000):
        rows += len(chunk)
        if station_col:
            stations.update(chunk[station_col].dropna().astype(str).unique())
        if date_col:
            d = chunk[date_col].dropna().astype(str)
            if len(d):
                lo, hi = d.min(), d.max()
                earliest = lo if earliest is None else min(earliest, lo)
                latest = hi if latest is None else max(latest, hi)
    return {"rows": rows, "stations": len(stations) if station_col else None,
            "earliest": earliest, "latest": latest}


def main():
    cpcb = count_csv(RAW / "cpcb_kaggle" / "station_hour.csv.gz", "Datetime", "StationId")
    era_files = list((RAW / "era5_openmeteo").glob("era5_*.csv.gz"))
    era = count_csv(era_files[0], "datetime_utc")
    era["grid_files"] = len(era_files)
    era["rows_one_cell"] = era.pop("rows")
    fires = [count_csv(f, "acq_date") for f in (RAW / "firms_viirs").glob("*.csv.gz")]
    firms = {"files": len(fires), "rows": sum(f["rows"] for f in fires),
             "earliest": min(f["earliest"] for f in fires),
             "latest": max(f["latest"] for f in fires)}
    result = {"CPCB_station_hour": cpcb, "ERA5_OpenMeteo": era, "NASA_FIRMS_VIIRS": firms,
              "note": "Source count only; original join and QC logic remain in scripts/data/06_build_hourly_features.py and qc.py."}
    (HERE / "source_summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
