"""Shared stage-4 helpers: stage-3 bench code, feature groups, saved models and predictions."""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGE4 = ROOT / "4_AdditionalAnalysis"
RESULTS, FIG = STAGE4 / "results", STAGE4 / "results" / "figures"
sys.path.insert(0, str(ROOT / "3_ModelAnalysis" / "scripts"))
import bench as B  # noqa: E402  (also puts the stage-1 style module on the path)
import viz as V  # noqa: E402,F401

FAMILY = {"pollutant_now": "Pollutant history", "pollutant_lag": "Pollutant history", "pollutant_rolling": "Pollutant history",
          "pollutant_trend": "Pollutant history", "neighbour": "Neighbour stations", "missingness": "Missingness",
          "meteorology": "Meteorology", "fire": "Fires", "calendar": "Calendar", "station": "Station location"}


def dictionary() -> pd.DataFrame:
    return pd.read_csv(B.STAGE2 / "results" / "feature_dictionary.csv")


def groups(selected_only: bool = True) -> dict[str, list[str]]:
    d = dictionary()
    d = d[d.selected] if selected_only else d
    return d.assign(family=d.group.map(FAMILY)).groupby("family").feature.apply(list).to_dict()


def model(name):
    return joblib.load(B.MODELS / f"{name}.joblib")


def predictions(name, split, pca=False):
    if name in ("Persistence", "Seasonal median"):
        return pd.read_parquet(B.PRED / f"{name.replace(' ', '_')}_{split}.parquet")
    return pd.read_parquet(B.PRED / f"{name}_{'pca' if pca else 'raw'}_{split}.parquet")

# one colour per model, used in every stage-4 figure (colour follows the entity)
MODEL_COLOR = {"DecisionTree": V.CAT[0], "RandomForest": V.CAT[1], "AdaBoost": V.CAT[2], "GradientBoosting": V.CAT[3],
               "XGBoost": V.CAT[4], "LightGBM": V.CAT[5], "CatBoost": V.CAT[6], "Persistence": V.TEXT}
