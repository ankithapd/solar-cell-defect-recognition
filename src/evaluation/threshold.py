
import numpy as np

from sklearn.metrics import f1_score


def find_best_threshold(
    labels,
    probabilities
):

    thresholds = np.linspace(
        0.05,
        0.95,
        91
    )

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        results.append({
            "threshold": float(threshold),
            "f1": float(score)
        })

    # Select maximum F1.
    # For ties, prefer the threshold closest to 0.5.
    # If still tied, prefer the lower threshold.

    best_result = min(
        results,
        key=lambda result: (
            -result["f1"],
            round(abs(result["threshold"] - 0.5), 10),
            result["threshold"]
        )
    )

    return (
        best_result["threshold"],
        results
    )
