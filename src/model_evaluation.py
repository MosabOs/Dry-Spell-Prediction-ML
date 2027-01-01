import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def get_model_metrics(y_true, y_pred, model_name, threshold="Default"):
    """Return standard binary-classification metrics and confusion counts."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")
    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if y_true.size != y_pred.size:
        raise ValueError(
            f"y_true and y_pred must have the same length; "
            f"got {y_true.size} and {y_pred.size}."
        )

    valid_labels = {0, 1}
    if not set(np.unique(y_true)).issubset(valid_labels):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    if not set(np.unique(y_pred)).issubset(valid_labels):
        raise ValueError("y_pred must contain only binary labels 0 and 1.")

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Positives": int(tp),
        "Predicted Positives": int(np.count_nonzero(y_pred == 1)),
    }
