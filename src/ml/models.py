from xgboost import XGBClassifier

from src.config import RANDOM_STATE


MODEL_REGISTRY = {
    "xgboost": {
        "name": "XGBoost",
        "cls": XGBClassifier,
        "params": {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.05,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "gamma": 0.3,
            "random_state": RANDOM_STATE,
            "eval_metric": "logloss",
            "n_jobs": -1,
        },
    },
}


def build_model(key):
    cfg = MODEL_REGISTRY[key]
    return cfg["cls"](**cfg["params"])
