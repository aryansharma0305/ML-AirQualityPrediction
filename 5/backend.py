"""Backend for the forecast UI - thin layer over the trained stage-3 models and the stage-2 feature table.

Nothing here is precomputed for display: every forecast, probability, explanation and what-if result is
computed live by the saved models from the 80 features of the chosen station-hour.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ART = HERE / "artifacts"
MODEL_DIR = ROOT / "3_ModelAnalysis" / "data" / "models"
S2, S3, S4 = ROOT / "2_FeatureEngineering" / "results", ROOT / "3_ModelAnalysis" / "results", ROOT / "4_AdditionalAnalysis" / "results"
ORDER = ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
ENSEMBLE = ["RandomForest", "GradientBoosting", "LightGBM"]
MODEL_COLOR = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"])) | {
    "Ensemble (RF+GB+LGBM)": "#0e3d7e", "Persistence": "#a3a3a3"}
HORIZON = pd.Timedelta(hours=24)

# CPCB National AQI bands for PM2.5 (µg/m³) with the official colours and health statements
CATEGORIES = [
    (30, "Good", "#00b050", "Minimal impact."),
    (60, "Satisfactory", "#92d050", "Minor breathing discomfort to sensitive people."),
    (90, "Moderate", "#ffff00", "Breathing discomfort to people with lung or heart disease, children and older adults."),
    (120, "Poor", "#ff9900", "Breathing discomfort to most people on prolonged exposure."),
    (250, "Very Poor", "#ff0000", "Respiratory illness on prolonged exposure."),
    (float("inf"), "Severe", "#c00000", "Affects healthy people and seriously impacts those with existing diseases."),
]


def category(pm25: float) -> dict:
    for hi, name, color, health in CATEGORIES:
        if pm25 <= hi:
            return {"name": name, "color": color, "health": health}
    return {}


# ------------------------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def features() -> list[str]:
    return json.loads((S2 / "selection_manifest.json").read_text())["selected_features"]


@lru_cache(maxsize=1)
def dictionary() -> pd.DataFrame:
    return pd.read_csv(S2 / "feature_dictionary.csv").set_index("feature")


def stations() -> pd.DataFrame:
    s = pd.read_csv(ART / "stations.csv", parse_dates=["first_issue", "last_issue"])
    return s.set_index("StationId")


def station_rows(sid: str) -> pd.DataFrame:
    """Every usable hour of one station in the held-out period (2019 - Jun 2020)."""
    return pd.read_parquet(ART / "replay.parquet", filters=[("StationId", "==", sid)]).reset_index(drop=True)


def rows_at(issue: pd.Timestamp) -> pd.DataFrame:
    """All stations at one issue hour (for the map)."""
    return pd.read_parquet(ART / "replay.parquet", filters=[("datetime", "==", pd.Timestamp(issue))]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------- models
def load_models() -> dict:
    missing = [m for m in ORDER if not (MODEL_DIR / f"{m}.joblib").exists()]
    if missing:
        raise FileNotFoundError(f"Trained models not found for {missing}. Run 3_ModelAnalysis/scripts/04_benchmark.py first.")
    return {m: joblib.load(MODEL_DIR / f"{m}.joblib") for m in ORDER}


def forecast_table(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Forecast for each row and model: PM2.5 at t+24, CPCB category, P(Poor), and both alert decisions."""
    X = rows[features()]
    out = []
    for m in [m for m in ORDER if m in models]:
        b = models[m]
        pm = np.maximum(b["reg"].predict(X), 0)
        prob = b["cls"].predict_proba(X)[:, 1]
        out.append(pd.DataFrame({"row": np.arange(len(rows)), "model": m, "forecast": pm, "p_poor": prob,
                                 "alert_from_forecast": pm >= b["threshold_forecast"], "alert_direct": prob >= b["threshold_probability"]}))
    f = pd.concat(out, ignore_index=True)
    parts = [f]
    if all(m in models for m in ENSEMBLE):
        parts.append(_ensemble(f, models))
    per = pd.DataFrame({"row": np.arange(len(rows)), "model": "Persistence", "forecast": rows.pm25_t0.to_numpy(), "p_poor": np.nan,
                        "alert_from_forecast": rows.pm25_t0.to_numpy() > 90, "alert_direct": np.nan})
    f = pd.concat([*parts, per], ignore_index=True)
    f["category"] = f.forecast.map(lambda v: category(v)["name"])
    return f


def _ensemble(f, models):
    ens = f[f.model.isin(ENSEMBLE)].groupby("row")[["forecast", "p_poor"]].mean().reset_index()
    ens["model"] = "Ensemble (RF+GB+LGBM)"
    ens["alert_from_forecast"] = ens.forecast >= np.mean([models[m]["threshold_forecast"] for m in ENSEMBLE])
    ens["alert_direct"] = ens.p_poor >= np.mean([models[m]["threshold_probability"] for m in ENSEMBLE])
    return ens


def make_explainer(est):
    """SHAP TreeExplainer for one regressor (built once and cached by the app)."""
    import shap
    return shap.TreeExplainer(est)


def explain(explainer, row: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    """SHAP contributions (µg/m³) of each input to this one forecast; base value + contributions = forecast."""
    sv = np.asarray(explainer.shap_values(row[features()], check_additivity=False))[0]
    d = dictionary()
    e = pd.DataFrame({"feature": features(), "value": row[features()].iloc[0].to_numpy(), "contribution": sv})
    e["description"] = e.feature.map(d.description)
    e["group"] = e.feature.map(d.group)
    e = e.reindex(e.contribution.abs().sort_values(ascending=False).index)
    rest = e.iloc[top:]
    e = e.iloc[:top]
    if len(rest):
        e = pd.concat([e, pd.DataFrame([{"feature": f"{len(rest)} other inputs", "value": np.nan, "contribution": rest.contribution.sum(),
                                          "description": "sum of the remaining contributions", "group": "other"}])], ignore_index=True)
    return e.reset_index(drop=True)


def base_value(explainer) -> float:
    return float(np.ravel(explainer.expected_value)[0])


WHAT_IF = {  # feature: (label, unit) - physical drivers a forecaster can reason about
    "pm25_t0": ("PM2.5 now", "µg/m³"), "met_ws": ("Wind speed", "m/s"), "met_blh": ("Boundary-layer height", "m"),
    "met_rh": ("Relative humidity", "%"), "met_precip_24h_sum": ("Rain in the last 24 h", "mm"),
    "fire_count_300km_24h": ("Fires within 300 km (24 h)", "count"), "met_t2m": ("Temperature", "°C"),
}


def what_if(models: dict, row: pd.DataFrame, changes: dict) -> pd.DataFrame:
    """Re-run every model with some inputs changed. Coupled inputs are kept consistent:
    ventilation = BLH x wind speed; the PM2.5 neighbourhood/ewm values move with PM2.5 now."""
    new = row.copy()
    for f, v in changes.items():
        new[f] = v
    if "met_ws" in changes or "met_blh" in changes:
        new["met_vent"] = new.met_blh * new.met_ws
    if "pm25_t0" in changes and row.pm25_t0.iloc[0] > 0:
        k = changes["pm25_t0"] / row.pm25_t0.iloc[0]
        for f in ("pm25_ewm12h", "city_pm25_t0", "nearest_pm25_t0"):
            if f in new:
                new[f] = row[f] * k
    if "fire_count_300km_24h" in changes and row.fire_count_300km_24h.iloc[0] > 0:
        k = changes["fire_count_300km_24h"] / row.fire_count_300km_24h.iloc[0]
        for f in ("fire_count_100km_24h", "fire_upwind_300km_24h", "fire_count_300km_72h", "fire_count_300km_168h"):
            if f in new:
                new[f] = row[f] * k
    base = forecast_table(models, row)
    alt = forecast_table(models, new)
    return base[["model", "forecast"]].merge(alt[["model", "forecast", "category"]], on="model", suffixes=("_now", "_what_if"))


# -------------------------------------------------------------------------------------- reporting
def benchmark_tables() -> dict:
    out = {}
    for name, f in [("regression", "summary_regression_test.csv"), ("classification", "summary_classification_test.csv"),
                    ("subsets", "mae_by_subset_test.csv"), ("scenarios", "scenario_metrics.csv"), ("efficiency", "efficiency.csv")]:
        p = S3 / f
        if p.exists():
            out[name] = pd.read_csv(p)
    return out
