"""Report known versus unseen 2020 stations for each fitted model branch."""
from pathlib import Path
import pandas as pd
from run_benchmark import metrics

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE.parent / "2_FeatureEngineering" / "data" / "provisional_70_feature_matrix.parquet"

def main():
    d = pd.read_parquet(SOURCE, columns=["StationId", "split"])
    seen = set(d.loc[d.split.eq("train"), "StationId"])
    rows = []
    for path in sorted((HERE / "data").glob("predictions_*.parquet")):
        p = pd.read_parquet(path)
        p["station_group"] = p.StationId.map(lambda s: "known" if s in seen else "unseen")
        for group, part in p.groupby("station_group"):
            rows.append({"branch": path.stem.removeprefix("predictions_"),
                         "station_group": group, "rows": len(part),
                         "stations": part.StationId.nunique(),
                         **metrics(part.actual, part.predicted)})
    out = pd.DataFrame(rows).sort_values(["branch", "station_group"])
    out.to_csv(HERE / "results" / "spatial_generalization.csv", index=False)
    print(out[["branch", "station_group", "rows", "stations", "MAE"]].to_string(index=False))

if __name__ == "__main__":
    main()
