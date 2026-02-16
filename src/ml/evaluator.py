from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

def calc_metrics(y_true, y_pred, y_prob=None):
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        result["auc_roc"] = roc_auc_score(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        result["roc_curve"] = (fpr, tpr)
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        result["pr_curve"] = (prec, rec)
    return result

def print_metrics(name, metrics):
    print(f"\n{'=' * 50}")
    print(f"  {name}")
    print(f"{'=' * 50}")
    for k in ["accuracy", "precision", "recall", "f1"]:
        print(f"  {k.capitalize():>10}: {metrics[k]:.4f}")
    if "auc_roc" in metrics:
        print(f"  {'AUC-ROC':>10}: {metrics['auc_roc']:.4f}")
    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
