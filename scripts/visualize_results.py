from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml


ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "configs/experiment.yaml", encoding="utf-8") as file:
    config = yaml.safe_load(file)

METRICS_DIR = ROOT / config["results"]["metrics_dir"] / "formal"
FIGURES_DIR = ROOT / config["results"]["figures_dir"]

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

summary = pd.read_csv(
    METRICS_DIR / "experiment_summary.csv"
)

bootstrap = pd.read_csv(
    METRICS_DIR / "bootstrap_results.csv"
)

metrics = ["recall", "f1", "auroc"]
titles = ["Recall", "F1-score", "AUROC"]


def plot_main_results():

    main = summary[
        summary["variant"] == "main"
    ].set_index("experiment").loc[
        ["E1", "E2", "E3", "E4"]
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 5),
        sharey=True
    )

    labels = [
        "E1\nMono → Poly",
        "E2\nPoly → Mono",
        "E3\nMono → Mono",
        "E4\nPoly → Poly"
    ]

    colors = [
        "#D97706", "#D97706",
        "#2563EB", "#2563EB"
    ]

    for ax, metric, title in zip(axes, metrics, titles):

        ax.bar(
            labels,
            main[f"{metric}_mean"],
            yerr=main[f"{metric}_std"],
            color=colors,
            capsize=4
        )

        ax.set_title(title)
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis="x", labelsize=8)

    axes[0].set_ylabel("Score")

    fig.suptitle(
        "Within-Type and Cross-Type Classification Performance"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "main_experiment_results.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_transfer_gaps():

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 6),
        sharey=True
    )

    rows = [
        (variant, direction)
        for variant in ["main", "matched", "certain"]
        for direction in [
            "mono_to_poly_gap",
            "poly_to_mono_gap"
        ]
    ]

    labels = [
        f"{v.capitalize()} | "
        + ("Mono → Poly" if d == "mono_to_poly_gap"
           else "Poly → Mono")
        for v, d in rows
    ]

    for ax, metric, title in zip(axes, metrics, titles):

        for i, (variant, direction) in enumerate(rows):

            result = bootstrap[
                (bootstrap["variant"] == variant)
                & (bootstrap["comparison"] == direction)
                & (bootstrap["metric"] == metric)
            ].iloc[0]

            estimate = result["estimate"] * 100
            lower = result["ci_lower"] * 100
            upper = result["ci_upper"] * 100

            ax.errorbar(
                estimate,
                i,
                xerr=[
                    [estimate - lower],
                    [upper - estimate]
                ],
                fmt="o",
                color=(
                    "#2563EB" if i % 2 == 0
                    else "#0D9488"
                ),
                capsize=4
            )

        ax.axvline(
            0, color="gray", linestyle="--"
        )

        ax.set_title(title)
        ax.set_xlabel("Transfer gap (pp)")
        ax.set_xlim(-26, 30)

    axes[0].set_yticks(
        np.arange(len(labels)), labels
    )

    axes[0].invert_yaxis()

    fig.suptitle(
        "Transfer Gaps with 95% Bootstrap Confidence Intervals"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "transfer_gap_confidence_intervals.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


if __name__ == "__main__":

    plot_main_results()
    plot_transfer_gaps()

    print("All research figures generated successfully.")
    print("Saved to:", FIGURES_DIR)