"""Read-only audit of the three existing hourly samples and their source metadata."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1] / "results"
SOURCE = ROOT / "dataset" / "processed"
KEY = ["StationId", "datetime", "target_datetime"]


def main():
    fd = pd.read_csv(SOURCE / "feature_dictionary_hourly.csv")
    forecast = fd.loc[fd.use_in_forecast, "feature"].tolist()
    dfs = {name: pd.read_parquet(SOURCE / f"station_hour_features_{name}_sample.parquet")
           for name in ("none", "ffill", "profile")}
    base = dfs["none"]
    report = {"rows": len(base), "columns": len(base.columns), "forecast_features": len(forecast),
              "ablation_columns": [c for c in base if c.startswith("abl_tgt_")],
              "stations": int(base.StationId.nunique()), "cities": int(base.City.nunique()),
              "date_min": str(base.datetime.min()), "date_max": str(base.datetime.max()),
              "duplicate_station_hour": int(base.duplicated(["StationId", "datetime"]).sum()),
              "target_offset_errors": int(((base.target_datetime-base.datetime) != pd.Timedelta(hours=24)).sum()),
              "class_rate_by_split": base.groupby("split").target_poor_t24.agg(["size", "mean"]).round(4).to_dict("index"),
              "feature_missing_by_variant": {k: int(d[forecast].isna().sum().sum()) for k,d in dfs.items()},
              "keys_match": all(base[KEY].equals(d[KEY]) for d in dfs.values()),
              "targets_match": all(base[["target_pm25_t24", "target_poor_t24"]].equals(d[["target_pm25_t24", "target_poor_t24"]]) for d in dfs.values()),
              "poor_label_errors": int((base.target_poor_t24 != (base.target_pm25_t24 > 90)).sum()),
              "split_target_year_errors": int(((base.split == "train") & (base.target_datetime.dt.year > 2018)).sum()
                    + ((base.split == "val") & (base.target_datetime.dt.year != 2019)).sum()
                    + ((base.split == "test") & (base.target_datetime.dt.year != 2020)).sum()),
              "zero_variance_features": [c for c in forecast if base[c].nunique(dropna=True) <= 1],
              "missing_pct_none": base[forecast].isna().mean().mul(100).round(2).sort_values(ascending=False).head(20).to_dict()}
    HERE.joinpath("audit_results.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))

if __name__ == "__main__":
    main()
