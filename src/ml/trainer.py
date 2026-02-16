import joblib
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import precision_recall_curve, f1_score
from imblearn.over_sampling import SMOTE

from src.config import RANDOM_STATE, TEST_SIZE, MODEL_DIR
from src.data.loader import load_telco_data
from src.data.preprocessor import ChurnPreprocessor
from src.ml.models import MODEL_REGISTRY, build_model
from src.ml.evaluator import calc_metrics, print_metrics


def _find_best_threshold(y_true, y_prob):
    """Threshold that maximizes F1."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = np.argmax(f1s)
    if best_idx < len(thresholds):
        return float(thresholds[best_idx])
    return 0.5


def run_training(cv=5, use_smote=True, verbose=True):
    """Train the winning model with 5-fold CV + SMOTE.
    No hyperparameter search - uses validated config from CV experiment."""

    df = load_telco_data()
    preprocessor = ChurnPreprocessor()
    X, y = preprocessor.fit_transform(df)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_trainval
    )

    smote = SMOTE(random_state=RANDOM_STATE)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    best_key = None
    best_f1 = -1

    for key, cfg in MODEL_REGISTRY.items():
        if verbose:
            print(f"\nTraining {cfg['name']} with {cv}-fold CV...")

        model = build_model(key)

        cv_val_f1s = []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_tr, X_va = X_train[tr_idx], X_train[va_idx]
            y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

            if use_smote:
                X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

            fold_model = build_model(key)
            fold_model.fit(X_tr, y_tr)

            y_va_prob = fold_model.predict_proba(X_va)[:, 1]
            th = _find_best_threshold(y_va, y_va_prob)
            cv_val_f1s.append(f1_score(y_va, (y_va_prob >= th).astype(int)))

        mean_cv_f1 = np.mean(cv_val_f1s)
        std_cv_f1 = np.std(cv_val_f1s)
        if verbose:
            print(f"  CV F1: {mean_cv_f1:.4f} +/- {std_cv_f1:.4f}")

        if use_smote:
            X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
        else:
            X_train_sm, y_train_sm = X_train, y_train

        model.fit(X_train_sm, y_train_sm)

        y_val_prob = model.predict_proba(X_val)[:, 1]
        threshold = _find_best_threshold(y_val, y_val_prob)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        metrics = calc_metrics(y_test, y_pred, y_prob)
        if verbose:
            print_metrics(cfg["name"], metrics)
            print(f"  Threshold: {threshold:.3f}")

        results[key] = {
            "model": model,
            "metrics": metrics,
            "cv_f1_mean": mean_cv_f1,
            "cv_f1_std": std_cv_f1,
            "threshold": threshold,
        }

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_key = key

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(results[best_key]["model"], MODEL_DIR / "model.joblib")
    joblib.dump(results[best_key]["threshold"], MODEL_DIR / "threshold.joblib")
    preprocessor.save(MODEL_DIR)

    joblib.dump(
        {k: v["metrics"] for k, v in results.items()},
        MODEL_DIR / "training_results.joblib"
    )
    joblib.dump(preprocessor.feature_names, MODEL_DIR / "feature_names.joblib")

    if verbose:
        print(f"\nBest model: {MODEL_REGISTRY[best_key]['name']} "
              f"(F1={best_f1:.4f}, CV={results[best_key]['cv_f1_mean']:.4f}, "
              f"threshold={results[best_key]['threshold']:.3f})")
        print(f"Saved to {MODEL_DIR}")

    return results, best_key, preprocessor


if __name__ == "__main__":
    run_training()
