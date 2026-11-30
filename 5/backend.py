"""Backend for the air-quality category UI - a thin layer over the trained stage-3 classifiers and the stage-2 feature table.

The task is classification. For a station and issue hour t, two direct classifiers per model family predict the hour t + 24 h:
  * the CPCB PM2.5 category (six classes: Good ... Severe)            -> `<Model>_cat.joblib`  (stage 3, 07_multiclass.py)
  * whether it is "Poor or worse" (PM2.5 > 90 µg/m³), with the alert
    threshold chosen on 2019                                           -> `<Model>.joblib` "cls" (stage 3, 04_benchmark.py)
No PM2.5 value is forecast. Nothing is precomputed for display: every category, probability, explanation and what-if result
is computed live by the saved classifiers from the 80 features of the chosen station-hour.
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
ENSEMBLE_NAME = "Ensemble (RF+GB+LGBM)"
MODEL_COLOR = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"])) | {
    ENSEMBLE_NAME: "#0e3d7e", "Persistence": "#a3a3a3"}
HORIZON = pd.Timedelta(hours=24)
POOR = 90.0   # "Poor or worse" = PM2.5 above 90 µg/m³

# CPCB National AQI bands for PM2.5 (µg/m³) with the official colours and health statements
CATEGORIES = [
    (30, "Good", "#00b050", "Minimal impact."),
    (60, "Satisfactory", "#92d050", "Minor breathing discomfort to sensitive people."),
    (90, "Moderate", "#ffff00", "Breathing discomfort to people with lung or heart disease, children and older adults."),
    (120, "Poor", "#ff9900", "Breathing discomfort to most people on prolonged exposure."),
    (250, "Very Poor", "#ff0000", "Respiratory illness on prolonged exposure."),
    (float("inf"), "Severe", "#c00000", "Affects healthy people and seriously impacts those with existing diseases."),
]
NAMES = [c[1] for c in CATEGORIES]
COLOR = {c[1]: c[2] for c in CATEGORIES}
HEALTH = {c[1]: c[3] for c in CATEGORIES}
K = len(NAMES)
PROB_COLS = [f"p_{n}" for n in NAMES]


def category(pm25: float) -> dict:
    """CPCB category of a measured PM2.5 value (used for the observed hour and for persistence, never as a model output)."""
    for hi, name, color, health in CATEGORIES:
        if pm25 <= hi:
            return {"name": name, "color": color, "health": health, "index": NAMES.index(name)}
    return {}


def category_index(pm25) -> np.ndarray:
    return np.searchsorted([30, 60, 90, 120, 250], np.asarray(pm25, dtype=float), side="left")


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
    """Per family: the six-class category classifier and the binary 'Poor or worse' classifier + its 2019 threshold."""
    need = [MODEL_DIR / f"{m}{s}.joblib" for m in ORDER for s in ("", "_cat")]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Trained classifiers not found: {missing}. Run 3_ModelAnalysis/scripts/04_benchmark.py and "
                                f"07_multiclass.py (or 5/scripts/train_ui_classifiers.py) first.")
    out = {}
    for m in ORDER:
        b, c = joblib.load(MODEL_DIR / f"{m}.joblib"), joblib.load(MODEL_DIR / f"{m}_cat.joblib")
        out[m] = {"cls": b["cls"], "threshold": float(b["threshold_probability"]), "cat": c["cat"]}
    return out


def _category_proba(est, X) -> np.ndarray:
    """Class probabilities in the fixed order Good ... Severe (a model may not have seen every class)."""
    p = est.predict_proba(X)
    full = np.zeros((len(X), K))
    full[:, np.asarray(est.classes_).astype(int)] = p
    return full


def predict_table(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (input row, model): predicted category, its probability, all six class probabilities,
    P(Poor or worse) from the binary classifier and the early-warning decision."""
    X = rows[features()]
    out = []
    for m in [m for m in ORDER if m in models]:
        b = models[m]
        d = pd.DataFrame(_category_proba(b["cat"], X), columns=PROB_COLS)
        d.insert(0, "row", np.arange(len(rows)))
        d.insert(1, "model", m)
        d["p_poor"] = b["cls"].predict_proba(X)[:, 1]
        d["threshold"] = b["threshold"]
        out.append(d)
    f = pd.concat(out, ignore_index=True)
    parts = [f]
    if all(m in models for m in ENSEMBLE):
        ens = f[f.model.isin(ENSEMBLE)].groupby("row")[[*PROB_COLS, "p_poor"]].mean().reset_index()
        ens["model"] = ENSEMBLE_NAME
        ens["threshold"] = float(np.mean([models[m]["threshold"] for m in ENSEMBLE]))
        parts.append(ens)
    # persistence: tomorrow's category = today's category; alert if PM2.5 now is already Poor or worse
    now = category_index(rows.pm25_t0.to_numpy())
    per = pd.DataFrame(np.eye(K)[now], columns=PROB_COLS)
    per.insert(0, "row", np.arange(len(rows)))
    per.insert(1, "model", "Persistence")
    per["p_poor"] = np.nan
    per["threshold"] = np.nan
    per["persist_alert"] = rows.pm25_t0.to_numpy() > POOR
    f = pd.concat([*parts, per], ignore_index=True)
    P = f[PROB_COLS].to_numpy()
    f["cat_index"] = P.argmax(1)
    f["category"] = [NAMES[i] for i in f.cat_index]
    f["confidence"] = P.max(1)
    f["p_poor_from_categories"] = P[:, 3:].sum(1)        # P(Poor) + P(Very Poor) + P(Severe) from the six-class model
    f["alert"] = np.where(f.model == "Persistence", f.persist_alert.astype("boolean").fillna(False).to_numpy(bool),
                          f.p_poor.to_numpy() >= f.threshold.to_numpy())
    return f.drop(columns=["persist_alert"])


# ------------------------------------------------------------------------------------ explanation
def make_explainer(est):
    """SHAP TreeExplainer for one binary 'Poor or worse' classifier (built once and cached by the app)."""
    import shap
    return shap.TreeExplainer(est)


def _positive_class(values):
    """SHAP returns class-1 contributions in several layouts depending on the library; normalise to (rows, features)."""
    if isinstance(values, list):
        return np.asarray(values[1])
    v = np.asarray(values)
    return v[..., 1] if v.ndim == 3 else v


def base_value(explainer) -> float:
    e = np.ravel(explainer.expected_value)
    return float(e[1] if len(e) == 2 else e[0])


def explain(explainer, est, row: pd.DataFrame, top: int = 12) -> tuple[pd.DataFrame, str]:
    """SHAP contributions of each input to P(Poor or worse) for this one row; base value + contributions = model output.
    Returns the table and the unit: 'probability' (forest / tree models) or 'log-odds' (boosted models)."""
    X = row[features()]
    sv = _positive_class(explainer.shap_values(X, check_additivity=False))[0]
    p = float(est.predict_proba(X)[0, 1])
    unit = "probability" if abs(base_value(explainer) + sv.sum() - p) < 1e-3 else "log-odds"
    d = dictionary()
    e = pd.DataFrame({"feature": features(), "value": X.iloc[0].to_numpy(), "contribution": sv})
    e["description"] = e.feature.map(d.description)
    e["group"] = e.feature.map(d.group)
    e = e.reindex(e.contribution.abs().sort_values(ascending=False).index)
    rest, e = e.iloc[top:], e.iloc[:top]
    if len(rest):
        e = pd.concat([e, pd.DataFrame([{"feature": f"{len(rest)} other inputs", "value": np.nan, "contribution": rest.contribution.sum(),
                                          "description": "sum of the remaining contributions", "group": "other"}])], ignore_index=True)
    return e.reset_index(drop=True), unit


# --------------------------------------------------------------------------------------- what-if
WHAT_IF = {  # feature: (label, unit) - physical drivers a forecaster can reason about
    "pm25_t0": ("PM2.5 now", "µg/m³"), "met_ws": ("Wind speed", "m/s"), "met_blh": ("Boundary-layer height", "m"),
    "met_rh": ("Relative humidity", "%"), "met_precip_24h_sum": ("Rain in the last 24 h", "mm"),
    "fire_count_300km_24h": ("Fires within 300 km (24 h)", "count"), "met_t2m": ("Temperature", "°C"),
}


def what_if(models: dict, row: pd.DataFrame, changes: dict) -> pd.DataFrame:
    """Re-run every classifier with some inputs changed. Coupled inputs are kept consistent:
    ventilation = BLH x wind speed; the PM2.5 neighbourhood/ewm values move with PM2.5 now; fire counts scale together."""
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
    cols = ["model", "category", "p_poor", "alert"]
    return predict_table(models, row)[cols].merge(predict_table(models, new)[cols], on="model", suffixes=("_now", "_what_if"))


# -------------------------------------------------------------------------------------- reporting
def benchmark_tables() -> dict:
    out = {}
    for name, f in [("binary", "cls_binary_summary.csv"), ("multiclass", "multiclass_metrics.csv"), ("per_class", "multiclass_per_class.csv")]:
        p = S3 / f
        if p.exists():
            out[name] = pd.read_csv(p)
    return out
