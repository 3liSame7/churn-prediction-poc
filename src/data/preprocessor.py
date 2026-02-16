import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.ml.feature_eng import add_engineered_features, get_feature_columns


class ChurnPreprocessor:
    """Wraps sklearn ColumnTransformer with feature engineering."""

    def __init__(self):
        self._transformer = None
        self._feature_names = None
        self._numeric, self._passthrough, self._categorical, self._drop = get_feature_columns()

    def _build_transformer(self):
        num_pipe = Pipeline([("scaler", StandardScaler())])

        cat_pipe = Pipeline([
            ("onehot", OneHotEncoder(
                drop="first",
                sparse_output=False,
                handle_unknown="infrequent_if_exist"
            ))
        ])

        self._transformer = ColumnTransformer(
            transformers=[
                ("num", num_pipe, self._numeric),
                ("cat", cat_pipe, self._categorical),
                ("pass", "passthrough", self._passthrough),
            ],
            remainder="drop"
        )

    def fit_transform(self, df):
        df = add_engineered_features(df)
        for col in self._drop:
            if col in df.columns:
                df = df.drop(columns=[col])

        y = df["Churn"].map({"Yes": 1, "No": 0})
        X = df.drop(columns=["Churn"])

        self._build_transformer()
        X_out = self._transformer.fit_transform(X)
        self._feature_names = self._transformer.get_feature_names_out()

        return X_out, y

    def transform(self, df):
        df = add_engineered_features(df)
        for col in self._drop:
            if col in df.columns:
                df = df.drop(columns=[col])
        if "Churn" in df.columns:
            df = df.drop(columns=["Churn"])
        return self._transformer.transform(df)

    @property
    def feature_names(self):
        return list(self._feature_names) if self._feature_names is not None else []

    def save(self, path: Path):
        joblib.dump(self._transformer, path / "preprocessor.joblib")

    def load(self, path: Path):
        self._transformer = joblib.load(path / "preprocessor.joblib")
        self._feature_names = self._transformer.get_feature_names_out()
