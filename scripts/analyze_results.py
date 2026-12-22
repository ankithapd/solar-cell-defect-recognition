from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "configs/experiment.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

PREDICTIONS = ROOT / config["results"]["predictions_dir"] / "formal"
OUTPUT = ROOT / config["results"]["metrics_dir"] / "formal"

SEEDS = config["experiments"]["seeds"]
ITERATIONS = config["evaluation"]["bootstrap_iterations"]
METRICS = ["recall", "f1", "auroc"]

rng = np.random.default_rng(42)


def load_predictions(variant, experiment, seed):

    path = PREDICTIONS / f"{variant}_{experiment}_seed{seed}.csv"

    df = pd.read_csv(path)

    if not df["image_path"].is_unique:
        raise ValueError(f"Duplicate predictions: {path}")

    return df.sort_values("image_path").reset_index(drop=True)


def bootstrap_weights(labels):

    n = len(labels)

    weights = np.zeros((ITERATIONS, n))

    # Preserve the original class distribution
    for label in [0, 1]:

        indices = np.flatnonzero(labels == label)

        if len(indices) == 0:
            raise ValueError("Both classes are required.")

        weights[:, indices] = rng.multinomial(
            len(indices),
            np.full(len(indices), 1 / len(indices)),
            size=ITERATIONS
        )

    # First row represents the original test set
    return np.vstack([np.ones(n), weights])


def calculate_weighted_metrics(df, weights):

    labels = df["actual_label"].to_numpy()
    scores = df["defect_score"].to_numpy()
    predictions = df["predicted_label"].to_numpy()

    tp = weights @ ((labels == 1) & (predictions == 1))
    fp = weights @ ((labels == 0) & (predictions == 1))
    fn = weights @ ((labels == 1) & (predictions == 0))

    recall = tp / (tp + fn)
    f1 = (2 * tp) / (2 * tp + fp + fn)

    # Calculate AUROC while handling tied scores
    order = np.argsort(scores)
    _, starts = np.unique(scores[order], return_index=True)

    ordered_weights = weights[:, order]

    positive = np.add.reduceat(
        ordered_weights * (labels[order] == 1),
        starts,
        axis=1
    )

    negative = np.add.reduceat(
        ordered_weights * (labels[order] == 0),
        starts,
        axis=1
    )

    auroc = (
        positive * (
            np.cumsum(negative, axis=1) - 0.5 * negative
        )
    ).sum(axis=1) / (
        positive.sum(axis=1) * negative.sum(axis=1)
    )

    return np.column_stack([recall, f1, auroc])


def compare_models(variant, within_id, cross_id):

    reference = load_predictions(
        variant, within_id, SEEDS[0]
    )

    labels = reference["actual_label"].to_numpy()

    weights = bootstrap_weights(labels)

    within_results = []
    cross_results = []

    for seed in SEEDS:

        within = load_predictions(
            variant, within_id, seed
        )

        cross = load_predictions(
            variant, cross_id, seed
        )

        for df in [within, cross]:

            assert df["image_path"].equals(
                reference["image_path"]
            )

            assert np.array_equal(
                df["actual_label"].to_numpy(),
                labels
            )

        within_results.append(
            calculate_weighted_metrics(within, weights)
        )

        cross_results.append(
            calculate_weighted_metrics(cross, weights)
        )

    return (
        np.mean(within_results, axis=0),
        np.mean(cross_results, axis=0)
    )


def summarize(variant, comparison, values):

    results = []

    for index, metric in enumerate(METRICS):

        lower, upper = np.percentile(
            values[1:, index],
            [2.5, 97.5]
        )

        results.append({
            "variant": variant,
            "comparison": comparison,
            "metric": metric,
            "estimate": values[0, index],
            "ci_lower": lower,
            "ci_upper": upper,
            "bootstrap_iterations": ITERATIONS
        })

    return results


def main():

    results = []

    for variant in ["main", "matched", "certain"]:

        print(f"Analyzing {variant} experiments...")

        e4, e1 = compare_models(variant, "E4", "E1")
        e3, e2 = compare_models(variant, "E3", "E2")

        poly_gap = e4 - e1
        mono_gap = e3 - e2

        comparisons = {
            "mono_to_poly_gap": poly_gap,
            "poly_to_mono_gap": mono_gap,
            "gap_asymmetry": poly_gap - mono_gap,
            "cross_score_difference": e2 - e1
        }

        for name, values in comparisons.items():

            results.extend(
                summarize(variant, name, values)
            )

    df = pd.DataFrame(results)

    output_path = OUTPUT / "bootstrap_results.csv"

    df.to_csv(output_path, index=False)

    print("\n=== BOOTSTRAP RESULTS ===")
    print(df.round(4).to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()