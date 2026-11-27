"""The seven benchmark models as factories, identical to the model notebooks.

    from src.zoo import MAKERS, make_tuned
    est = make_tuned("lightGbm", "reg")      # tuned hyper-parameters from reports/benchmark/*_best_params.json
"""
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from .modeling import SEED, best_params

ORDER = ["decisionTree", "randomForest", "adaBoost", "gradientBoosting", "xgBoost", "lightGbm", "catBoost"]
FAST = ["decisionTree", "randomForest", "xgBoost", "lightGbm", "catBoost"]   # < 1 min per fit


def decision_tree(task, p):
    return (DecisionTreeRegressor if task == "reg" else DecisionTreeClassifier)(random_state=SEED, **p)


def random_forest(task, p):
    cls = RandomForestRegressor if task == "reg" else RandomForestClassifier
    return cls(n_estimators=200, max_samples=0.5, n_jobs=-1, random_state=SEED, **p)


def ada_boost(task, p):
    base = (DecisionTreeRegressor if task == "reg" else DecisionTreeClassifier)(max_depth=p["max_depth"])
    cls = AdaBoostRegressor if task == "reg" else AdaBoostClassifier
    return cls(estimator=base, n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=SEED)


def gradient_boosting(task, p):
    cls = GradientBoostingRegressor if task == "reg" else GradientBoostingClassifier
    return cls(n_estimators=200, learning_rate=0.1, subsample=0.5, random_state=SEED, **p)


def xg_boost(task, p):
    c = dict(n_estimators=600, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
             n_jobs=-1, random_state=SEED, **p)
    return XGBRegressor(**c) if task == "reg" else XGBClassifier(eval_metric="logloss", **c)


def light_gbm(task, p):
    c = dict(n_estimators=600, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             min_child_samples=50, n_jobs=-1, random_state=SEED, verbose=-1, **p)
    return LGBMRegressor(**c) if task == "reg" else LGBMClassifier(**c)


def cat_boost(task, p):
    c = dict(iterations=800, learning_rate=0.08, thread_count=-1, random_seed=SEED, verbose=0,
             allow_writing_files=False, **p)
    return CatBoostRegressor(loss_function="RMSE", **c) if task == "reg" else CatBoostClassifier(loss_function="Logloss", **c)


MAKERS = {"decisionTree": decision_tree, "randomForest": random_forest, "adaBoost": ada_boost,
          "gradientBoosting": gradient_boosting, "xgBoost": xg_boost, "lightGbm": light_gbm, "catBoost": cat_boost}


def make_tuned(name: str, task: str = "reg"):
    return MAKERS[name](task, best_params(name))
