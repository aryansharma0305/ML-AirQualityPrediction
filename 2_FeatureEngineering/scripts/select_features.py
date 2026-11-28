"""Provisional train-only feature ranking for the 24-hour PM2.5 target."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1] / "results"
SRC = ROOT / "1_preprocesssinng and EDA" / "data" / "exploratory_scaled_matrix.parquet"
OUT = HERE.parent / "data"
EXCLUDE = {"StationId", "City", "State", "datetime", "target_datetime", "split",
           "target_pm25_t24", "target_poor_t24", "stationid_code", "city_code",
           "state_code", "season", "covid_phase_code"}


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(SRC)
    cols = [c for c in d.columns if c not in EXCLUDE]
    train = d.loc[d.split.eq("train")].sample(n=20000, random_state=42)
    X = train[cols].astype("float32")
    y = train.target_pm25_t24.to_numpy("float32")
    assert X.notna().sum().sum() == X.size
    variance = X.var()
    cols = variance[variance > 1e-10].index.tolist()
    X = X[cols]
    # Three different signals: monotonic effect, nonlinear dependence, and tree relevance.
    corr = X.corrwith(pd.Series(y, index=X.index), method="spearman").abs().fillna(0)
    mi_rows = X.sample(n=10000, random_state=43)
    mi = mutual_info_regression(mi_rows, train.loc[mi_rows.index, "target_pm25_t24"],
                                random_state=42, n_neighbors=3)
    forest = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=12, max_features=.7,
                                 n_jobs=-1, random_state=42)
    forest.fit(X, y)
    rank = pd.DataFrame({"feature": cols, "abs_spearman": corr.reindex(cols).to_numpy(),
                         "mutual_information": mi, "extra_trees_importance": forest.feature_importances_})
    for c in ("abs_spearman", "mutual_information", "extra_trees_importance"):
        rank[c + "_rank"] = rank[c].rank(ascending=False, method="average", pct=True)
    rank["consensus_score"] = 1 - rank[["abs_spearman_rank", "mutual_information_rank",
                                         "extra_trees_importance_rank"]].mean(axis=1)
    rank = rank.sort_values("consensus_score", ascending=False).reset_index(drop=True)
    rank["selected_70"] = rank.index < 70
    rank["reason"] = rank.apply(lambda r: (
        "supported by nonlinear dependence and tree relevance" if r.mutual_information_rank < .35
        and r.extra_trees_importance_rank < .35 else
        "supported by a strong monotonic association" if r.abs_spearman_rank < .35 else
        "retained by consensus of three train-only ranking methods"), axis=1)
    rank.to_csv(HERE / "feature_ranking.csv", index=False)
    chosen = rank.loc[rank.selected_70, "feature"].tolist()
    assert len(chosen) == 70
    keys = ["StationId", "City", "State", "datetime", "target_datetime", "split",
            "target_pm25_t24", "target_poor_t24"]
    d[keys + chosen].to_parquet(OUT / "provisional_70_feature_matrix.parquet", index=False)
    (HERE / "selection_manifest.json").write_text(json.dumps({"selected_count": len(chosen),
       "selected_features": chosen, "rank_fit_rows": len(train), "rank_fit_split": "train only",
       "warning": "Provisional. Source dataset has unresolved real-time availability and QC leakage."}, indent=2))
    print(f"selected {len(chosen)} from {len(cols)} eligible encoded features")

if __name__ == "__main__":
    main()
