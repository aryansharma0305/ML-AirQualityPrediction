"""Step 1 (stage 2): build every candidate feature on the full hourly grid, then draw the modelling sample.

Reads   ../1_preprocesssinng and EDA/data/hourly_prepared.parquet, dataset/raw (ERA5, FIRMS), metadata
Writes  data/features_full.parquet     all 1.9 M usable rows x all candidates (+ ids, targets, ablation cols)
        data/features_sample.parquet   stratified 300k-row sample used for modelling
        results/feature_catalogue.csv, results/sample_composition.csv, results/build_manifest.json
"""
import json

import numpy as np
import pandas as pd

import features as FE
from features import C

SAMPLE_ROWS = 300_000
SEED = 42


def main():
    FE.DATA.mkdir(exist_ok=True)
    FE.RESULTS.mkdir(exist_ok=True)
    stations, calendar = C.load_stations(), C.load_calendar()
    prep = pd.read_parquet(C.DATA / "hourly_prepared.parquet")
    rows = np.flatnonzero(prep.usable.to_numpy())
    era5, fires = FE.load_era5(), FE.load_fires()
    print(f"grid {len(prep):,} rows, usable {len(rows):,}; ERA5 {len(era5):,} cell-hours; FIRMS {len(fires):,} detections")

    X = FE.build(prep, stations, era5, fires, calendar, rows)
    cat = FE.feature_registry()
    feats = cat.feature.tolist()
    ids = prep.iloc[rows][["StationId", "Datetime", "target_datetime", "split", "target_pm25_t24", "target_poor_t24"]].reset_index(drop=True)
    ids = ids.rename(columns={"Datetime": "datetime"})
    s = stations.set_index("StationId")
    ids.insert(1, "City", ids.StationId.map(s.City))
    ids.insert(2, "State", ids.StationId.map(s.State))
    seen = set(ids.loc[ids.split == "train", "StationId"])
    ids["station_in_train"] = ids.StationId.isin(seen)
    full = pd.concat([ids, X], axis=1)
    nan = full[feats].isna().sum()
    assert nan.sum() == 0, nan[nan > 0]
    assert np.isfinite(full[feats].to_numpy("float32")).all()
    full.to_parquet(FE.DATA / "features_full.parquet", index=False, compression="zstd")
    cat.to_csv(FE.RESULTS / "feature_catalogue.csv", index=False)

    # Proportional stratified sample: every station x target-year x month keeps the same sampling
    # rate, so the station, season and year mix of the population is preserved exactly.
    frac = SAMPLE_ROWS / len(full)
    strata = [full.StationId, full.target_datetime.dt.year, full.target_datetime.dt.month]
    idx = full.groupby(strata, sort=False).sample(frac=frac, random_state=SEED).index.sort_values()
    sample = full.loc[idx].reset_index(drop=True)
    sample.to_parquet(FE.DATA / "features_sample.parquet", index=False, compression="zstd")

    comp = []
    for name, key in [("split", lambda d: d.split), ("target_year", lambda d: d.target_datetime.dt.year),
                      ("season", lambda d: d.target_datetime.dt.month.map(C.SEASON)), ("city", lambda d: d.City)]:
        a, b = key(full).value_counts(normalize=True), key(sample).value_counts(normalize=True)
        comp.append(pd.DataFrame({"dimension": name, "level": a.index.astype(str), "full_share": a.values,
                                  "sample_share": b.reindex(a.index).fillna(0).values}))
    comp = pd.concat(comp)
    comp["abs_diff_pp"] = (comp.full_share - comp.sample_share).abs() * 100
    comp.round(5).to_csv(FE.RESULTS / "sample_composition.csv", index=False)
    stats = pd.DataFrame({d: {"rows": len(x), "stations": x.StationId.nunique(), "poor_rate": x.target_poor_t24.mean(),
                              "pm25_mean": x.target_pm25_t24.mean(), "pm25_p99": x.target_pm25_t24.quantile(.99)}
                          for d, x in (("full", full), ("sample", sample))})
    manifest = {"usable_rows": len(full), "sample_rows": len(sample), "sampling": "proportional, stratified by station x target year x month",
                "sampling_fraction": round(frac, 5), "seed": SEED, "candidate_features": len(feats),
                "features_by_group": cat.groupby("group").size().to_dict(), "full_vs_sample": stats.round(4).to_dict(),
                "max_composition_gap_pp": round(float(comp.abs_diff_pp.max()), 4),
                "non_feature_columns": sorted(FE.NON_FEATURES)}
    (FE.RESULTS / "build_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({k: manifest[k] for k in ("usable_rows", "sample_rows", "candidate_features", "features_by_group", "max_composition_gap_pp")}, indent=2))
    print(stats.round(3))


if __name__ == "__main__":
    main()
