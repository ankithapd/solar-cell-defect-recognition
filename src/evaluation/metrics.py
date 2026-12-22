
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def calculate_metrics(
    labels,
    probabilities,
    threshold=0.5
):

    labels = np.asarray(labels).reshape(-1)
    probabilities = np.asarray(probabilities).reshape(-1)

    if len(labels) != len(probabilities):
        raise ValueError("Labels and predictions must match.")

    if len(labels) == 0:
        raise ValueError("Empty evaluation dataset.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction scores.")

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    auroc = (
        roc_auc_score(labels, probabilities)
        if len(np.unique(labels)) == 2
        else float("nan")
    )

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),
        "auroc": float(auroc),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_samples": len(labels)
    }
