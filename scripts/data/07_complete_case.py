"""Complete-case table (secondary experiment): rows with no missing forecast feature.

Built from the non-imputed table (06 --impute none: QC-cleaned, Xylene already dropped). Keeps
rows where every forecast feature and target_pm25_t24 are present. Features that become constant
under this filter (the is_missing_* flags and hours_since_pm25 are always 0) are dropped.

Note for the report: this keeps only stations that measure (almost) every pollutant, so it does not
preserve all stations. Use it as a justified secondary experiment next to the imputed tables.

Output: dataset/processed/station_hour_features_complete.parquet
        dataset/processed/feature_dictionary_complete.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "dataset" / "processed"


def main():
    fd = pd.read_csv(PROC / "feature_dictionary_hourly.csv")
    forecast = fd[fd.use_in_forecast].feature.tolist()

    df = pd.read_parquet(PROC / "station_hour_features_none.parquet")
    df = df[df[forecast + ["target_pm25_t24"]].notna().all(axis=1)].reset_index(drop=True)

    constant = [c for c in fd.feature if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constant)
    fd = fd[~fd.feature.isin(constant)].reset_index(drop=True)
    fd["pct_missing"] = (df[fd.feature].isna().mean() * 100).round(2).to_numpy()

    df.to_parquet(PROC / "station_hour_features_complete.parquet", index=False)
    fd.to_csv(PROC / "feature_dictionary_complete.csv", index=False)

    print(f"rows {len(df):,} | stations {df.StationId.nunique()} | cities {df.City.nunique()} | "
          f"forecast features {int(fd.use_in_forecast.sum())} | poor rate {df.target_poor_t24.mean():.1%}")
    print(f"dropped constant columns ({len(constant)}): {constant}")
    print(df.groupby("split").agg(rows=("StationId", "size"), stations=("StationId", "nunique"),
                                  cities=("City", "nunique"), poor_rate=("target_poor_t24", "mean"))
          .loc[["train", "val", "test"]].round(3).to_string())
    print("cities:", df.groupby("City").StationId.agg(["nunique", "size"]).sort_values("size", ascending=False)
          .apply(lambda r: f"{r.name} ({r['nunique']}·{r['size']:,})", axis=1).tolist())


if __name__ == "__main__":
    main()
