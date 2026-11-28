"""Exploratory preprocessing of immutable repository samples.

This cannot repair issues baked into the source feature tables; see REVIEW.md.
Outputs are exploratory and must not be described as deployment-safe forecasts.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1] / "results"
OUT = HERE.parent / "data"
SRC = ROOT / "dataset" / "processed"
CATEGORY = ["stationid_code", "city_code", "state_code", "season", "covid_phase_code"]


def main():
    OUT.mkdir(exist_ok=True)
    fd = pd.read_csv(SRC / "feature_dictionary_hourly.csv")
    features = fd.loc[fd.use_in_forecast, "feature"].tolist()
    raw = pd.read_parquet(SRC / "station_hour_features_none_sample.parquet")
    filled = pd.read_parquet(SRC / "station_hour_features_ffill_sample.parquet")
    profile = pd.read_parquet(SRC / "station_hour_features_profile_sample.parquet")
    keys = ["StationId", "datetime", "target_datetime"]
    assert raw[keys].equals(filled[keys]) and raw[keys].equals(profile[keys])
    assert filled[features].notna().all().all()
    assert (filled.target_datetime - filled.datetime == pd.Timedelta(hours=24)).all()
    assert not any(c.startswith("abl_tgt_") for c in features)

    # Preserve all 106 source features in the unscaled table. Include targets and identifiers.
    retained = filled[keys + ["City", "State", "split", "target_pm25_t24", "target_poor_t24",
                              "target_pm25_next24h_mean", "target_poor_next24h"] + features].copy()
    retained.to_parquet(OUT / "retained_106_features.parquet", index=False)

    # Report source missingness and how much the existing imputation variants changed.
    missing = pd.DataFrame({"feature": features,
                            "none_missing_pct": raw[features].isna().mean().mul(100).to_numpy(),
                            "ffill_missing_pct": filled[features].isna().mean().mul(100).to_numpy(),
                            "profile_missing_pct": profile[features].isna().mean().mul(100).to_numpy()})
    missing.to_csv(HERE / "missingness_comparison.csv", index=False)

    # Keep original code columns for traceability; add valid one-hot encodings for modelling.
    x = filled[features].copy()
    for c in CATEGORY:
        x[c] = x[c].astype("int32")
    encoded = pd.get_dummies(x[CATEGORY].astype(str), prefix=CATEGORY, dtype="int8")
    x = pd.concat([x, encoded], axis=1)
    numeric = [c for c in features if c not in CATEGORY]
    train = filled.split.eq("train").to_numpy()

    # Outlier handling: identify anomalous inputs with train-only robust fences.
    # Preserve genuine high-pollution episodes and the unmodified target.
    outlier_cols = [c for c in numeric if not c.startswith("is_missing_") and
                    c not in ("is_weekend", "is_public_holiday", "is_diwali", "diwali_window", "is_lockdown")]
    fences = {}
    outlier_count = np.zeros(len(x), dtype="int16")
    for c in outlier_cols:
        lo, hi = np.nanquantile(x.loc[train, c], [0.001, 0.999])
        flagged = ((x[c] < lo) | (x[c] > hi)).to_numpy()
        outlier_count += flagged.astype("int16")
        fences[c] = {"low": float(lo), "high": float(hi),
                     "flagged_pct": float(flagged.mean() * 100)}
    (HERE / "outlier_fences.json").write_text(json.dumps(fences, indent=2))
    x["outlier_count"] = outlier_count
    x["outlier_any"] = (outlier_count > 0).astype("int8")

    # Scale only continuous values, fitting on the chronological train period.
    binary = [c for c in numeric if x[c].dropna().isin([0, 1]).all()]
    continuous = [c for c in numeric if c not in binary]
    scaled = StandardScaler().fit(x.loc[train, continuous].astype("float64"))
    x[continuous] = scaled.transform(x[continuous].astype("float64")).astype("float32")
    assert np.isfinite(x.select_dtypes(include=np.number).to_numpy()).all()
    matrix = pd.concat([filled[keys + ["City", "State", "split", "target_pm25_t24", "target_poor_t24"]], x], axis=1)
    matrix.to_parquet(OUT / "exploratory_scaled_matrix.parquet", index=False)
    meta = {"source_features_retained": len(features), "matrix_features": len(x.columns),
            "categorical_original_codes": CATEGORY, "one_hot_columns": encoded.columns.tolist(),
            "continuous_scaled": continuous, "binary_unscaled": binary,
            "scaler_train_mean": dict(zip(continuous, scaled.mean_.tolist())),
            "scaler_train_scale": dict(zip(continuous, scaled.scale_.tolist())),
            "class_rates": filled.groupby("split").target_poor_t24.mean().to_dict(),
            "train_class_weight_positive": float((~filled.loc[train, "target_poor_t24"].astype(bool)).sum() /
                                                 filled.loc[train, "target_poor_t24"].sum()),
            "limitations": "Exploratory only. Existing ERA5, QC and training profile leakage require source rebuild."}
    (HERE / "preprocessing_manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"retained {len(features)} original features; exploratory matrix has {len(x.columns)} columns")

if __name__ == "__main__":
    main()
