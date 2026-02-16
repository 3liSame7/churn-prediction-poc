import joblib
import pandas as pd
from pathlib import Path

from src.config import MODEL_DIR
from src.data.preprocessor import ChurnPreprocessor
from src.data.schema import CustomerFeatures, PredictionResult


class ChurnPredictor:
    """Loads a saved model + preprocessor and runs churn predictions."""

    def __init__(self, model_dir: Path = None):
        model_dir = model_dir or MODEL_DIR
        self._model = joblib.load(model_dir / "model.joblib")
        self._preprocessor = ChurnPreprocessor()
        self._preprocessor.load(model_dir)
        self._feature_names = joblib.load(model_dir / "feature_names.joblib")

        thresh_path = model_dir / "threshold.joblib"
        self._threshold = joblib.load(thresh_path) if thresh_path.exists() else 0.5

    def predict(self, features: CustomerFeatures) -> PredictionResult:
        row = {
            "gender": features.gender,
            "Senior_Citizen": features.senior_citizen,
            "Is_Married": features.is_married,
            "Dependents": features.dependents,
            "tenure": features.tenure,
            "Phone_Service": features.phone_service,
            "Dual": features.dual,
            "Internet_Service": features.internet_service.value,
            "Online_Security": features.online_security,
            "Online_Backup": features.online_backup,
            "Device_Protection": features.device_protection,
            "Tech_Support": features.tech_support,
            "Streaming_TV": features.streaming_tv,
            "Streaming_Movies": features.streaming_movies,
            "Contract": features.contract.value,
            "Paperless_Billing": features.paperless_billing,
            "Payment_Method": features.payment_method.value,
            "Monthly_Charges": features.monthly_charges,
            "Total_Charges": features.total_charges,
        }
        df = pd.DataFrame([row])
        X = self._preprocessor.transform(df)

        proba = self._model.predict_proba(X)[0][1]
        label = "Yes" if proba >= self._threshold else "No"

        if proba < 0.3:
            risk = "Low"
        elif proba < 0.6:
            risk = "Medium"
        else:
            risk = "High"

        top_factors = self._get_top_factors(X)

        return PredictionResult(
            churn=label,
            probability=round(proba, 4),
            risk_level=risk,
            top_factors=top_factors,
        )

    def _get_top_factors(self, X, n=3):
        if not hasattr(self._model, "feature_importances_"):
            return []

        importances = self._model.feature_importances_
        names = self._feature_names

        if len(names) != len(importances):
            return []

        weighted = importances * X[0]
        top_idx = weighted.argsort()[-n:][::-1]

        factors = []
        for i in top_idx:
            if weighted[i] > 0:
                clean_name = names[i].replace("cat__", "").replace("num__", "").replace("pass__", "")
                factors.append(clean_name)
        return factors
