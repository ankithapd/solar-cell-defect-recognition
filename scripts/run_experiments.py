
from pathlib import Path
import argparse
import hashlib
import time

import numpy as np
import pandas as pd
import torch
import yaml

from torch import nn

from src.models.baseline_cnn import BaselineCNN

from src.data.loaders import (
    build_source_loaders,
    build_test_loader
)

from src.training.engine import fit

from src.evaluation.predict import generate_predictions
from src.evaluation.metrics import calculate_metrics
from src.evaluation.threshold import find_best_threshold

from src.utils.reproducibility import set_seed, get_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs/experiment.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

MANIFEST_PATH = (
    PROJECT_ROOT
    / config["dataset"]["splits_dir"]
    / "dataset_splits.csv"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / config["results"]["checkpoints_dir"]
    / "formal"
)

METRICS_DIR = (
    PROJECT_ROOT
    / config["results"]["metrics_dir"]
    / "formal"
)

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / config["results"]["predictions_dir"]
    / "formal"
)

for directory in [
    CHECKPOINT_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==================================================
# 1. EXPERIMENT CONFIGURATION
# ==================================================

TECHNOLOGIES = ["mono", "poly"]

VARIANTS = ["main", "matched", "certain"]

SEEDS = config["experiments"]["seeds"]

manifest = pd.read_csv(MANIFEST_PATH)

training_counts = (
    manifest[manifest["split"] == "train"]
    .groupby("cell_type")
    .size()
    .to_dict()
)

MATCHED_SIZE = min(training_counts.values())

PROTOCOL_HASH = hashlib.sha256(
    CONFIG_PATH.read_bytes()
    + MANIFEST_PATH.read_bytes()
).hexdigest()


def effective_variant(variant, source):

    # Reuse the main model if no reduction is needed
    if (
        variant == "matched"
        and training_counts[source] == MATCHED_SIZE
    ):
        return "main"

    return variant


def get_run_name(variant, source, seed):

    variant = effective_variant(variant, source)

    return f"{variant}_{source}_seed{seed}"


def create_model(model_config, device):

    return BaselineCNN(
        input_channels=model_config["input_channels"],
        convolution_channels=(
            model_config["convolution_channels"]
        ),
        dropout=model_config["dropout"]
    ).to(device)


def load_checkpoint(path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["protocol_hash"] != PROTOCOL_HASH:
        raise RuntimeError(
            f"Configuration or dataset split changed: {path}"
        )

    return checkpoint


# ==================================================
# 2. TRAIN ONE SOURCE MODEL
# ==================================================

def train_source_model(variant, source, seed):

    variant = effective_variant(variant, source)

    run_name = get_run_name(
        variant, source, seed
    )

    checkpoint_path = (
        CHECKPOINT_DIR / f"{run_name}.pt"
    )

    if checkpoint_path.exists():

        load_checkpoint(checkpoint_path)

        print(f"\nSkipping completed run: {run_name}")

        return

    print("\n" + "=" * 60)
    print("TRAINING RUN:", run_name)
    print("=" * 60)

    start_time = time.perf_counter()

    set_seed(seed)

    device = get_device(
        config["training"]["device"]
    )

    certain_only = variant == "certain"

    train_size = (
        MATCHED_SIZE
        if variant == "matched"
        else None
    )

    data = build_source_loaders(
        project_root=PROJECT_ROOT,
        config=config,
        source_type=source,
        seed=seed,
        certain_only=certain_only,
        train_size=train_size
    )

    train_count = len(data["train_loader"].dataset)

    val_count = len(data["val_loader"].dataset)

    print("Device:", device)
    print("Training samples:", train_count)
    print("Validation samples:", val_count)

    model_config = config["model"]

    model = create_model(model_config, device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=data["pos_weight"].to(device)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    result = fit(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=config["training"]["epochs"],
        patience=(
            config["training"]["early_stopping_patience"]
        )
    )

    # Select threshold from source validation only
    labels, scores = generate_predictions(
        model,
        data["val_loader"],
        device
    )

    threshold, threshold_results = (
        find_best_threshold(labels, scores)
    )

    validation_metrics = calculate_metrics(
        labels,
        scores,
        threshold=threshold
    )

    elapsed = time.perf_counter() - start_time

    checkpoint = {
        "model_state_dict": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "model_config": model_config,
        "variant": variant,
        "source_type": source,
        "seed": seed,
        "mean": data["mean"],
        "std": data["std"],
        "pos_weight": data["pos_weight"].item(),
        "threshold": threshold,
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"],
        "train_samples": train_count,
        "validation_samples": val_count,
        "training_seconds": elapsed,
        "training_device": str(device),
        "torch_version": str(torch.__version__),
        "protocol_hash": PROTOCOL_HASH
    }

    # Save training and validation records
    pd.DataFrame(result["history"]).to_csv(
        METRICS_DIR / f"{run_name}_history.csv",
        index=False
    )

    pd.DataFrame(threshold_results).to_csv(
        METRICS_DIR / f"{run_name}_thresholds.csv",
        index=False
    )

    pd.DataFrame([validation_metrics]).to_csv(
        METRICS_DIR / f"{run_name}_validation.csv",
        index=False
    )

    # Record the exact training images
    data["train_loader"].dataset.df.to_csv(
        METRICS_DIR / f"{run_name}_training_samples.csv",
        index=False
    )

    # Save checkpoint safely
    temporary_path = checkpoint_path.with_suffix(
        ".tmp"
    )

    torch.save(checkpoint, temporary_path)

    temporary_path.replace(checkpoint_path)

    print("\nCompleted:", run_name)
    print("Best epoch:", result["best_epoch"])
    print("Selected threshold:", round(threshold, 4))
    print("Validation F1:", round(validation_metrics["f1"], 4))
    print("Training seconds:", round(elapsed, 2))
    print("Checkpoint:", checkpoint_path)


# ==================================================
# 3. EVALUATE ONE EXPERIMENT
# ==================================================

def evaluate_experiment(
    variant,
    experiment_id,
    source,
    target,
    seed
):

    run_name = get_run_name(
        variant, source, seed
    )

    checkpoint = load_checkpoint(
        CHECKPOINT_DIR / f"{run_name}.pt"
    )

    device = get_device(
        config["training"]["device"]
    )

    model = create_model(
        checkpoint["model_config"],
        device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test_loader = build_test_loader(
        project_root=PROJECT_ROOT,
        config=config,
        target_type=target,
        mean=checkpoint["mean"],
        std=checkpoint["std"],
        certain_only=(variant == "certain")
    )

    labels, scores = generate_predictions(
        model,
        test_loader,
        device
    )

    threshold = checkpoint["threshold"]

    metrics = calculate_metrics(
        labels,
        scores,
        threshold=threshold
    )

    # Preserve prediction alignment for bootstrap analysis
    test_df = test_loader.dataset.df

    assert np.array_equal(
        labels,
        test_df["label"].to_numpy()
    )

    predictions = pd.DataFrame({
        "image_path": test_df["image_path"],
        "actual_label": labels.astype(int),
        "defect_score": scores,
        "predicted_label": (
            scores >= threshold
        ).astype(int),
        "threshold": threshold
    })

    evaluation_name = (
        f"{variant}_{experiment_id}_seed{seed}"
    )

    predictions.to_csv(
        PREDICTIONS_DIR / f"{evaluation_name}.csv",
        index=False
    )

    result = {
        "variant": variant,
        "experiment": experiment_id,
        "source": source,
        "target": target,
        "seed": seed,
        "model_run": run_name,
        "train_samples": checkpoint["train_samples"],
        "best_epoch": checkpoint["best_epoch"],
        **metrics
    }

    pd.DataFrame([result]).to_csv(
        METRICS_DIR / f"{evaluation_name}.csv",
        index=False
    )

    print(
        f"{evaluation_name} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f} | "
        f"AUROC: {metrics['auroc']:.4f}"
    )

    return result


# ==================================================
# 4. COMPLETE EVALUATION
# ==================================================

def evaluate_all():

    # Verify all required models before accessing test sets
    for variant in VARIANTS:
        for seed in SEEDS:
            for source in TECHNOLOGIES:

                run_name = get_run_name(
                    variant, source, seed
                )

                path = CHECKPOINT_DIR / f"{run_name}.pt"

                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing required checkpoint: {path}"
                    )

                load_checkpoint(path)

    results = []

    for variant in VARIANTS:

        for seed in SEEDS:

            for experiment_id, experiment in (
                config["experiments"]["configurations"].items()
            ):

                result = evaluate_experiment(
                    variant=variant,
                    experiment_id=experiment_id,
                    source=experiment["train"],
                    target=experiment["test"],
                    seed=seed
                )

                results.append(result)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        METRICS_DIR / "all_experiment_results.csv",
        index=False
    )

    summary = results_df.groupby(
        ["variant", "experiment"]
    )[
        ["accuracy", "precision", "recall", "f1", "auroc"]
    ].agg(["mean", "std"])

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary.to_csv(
        METRICS_DIR / "experiment_summary.csv"
    )

    print("\n=== EXPERIMENT SUMMARY ===")
    print(summary.round(4).to_string())

    print("\nTotal evaluations:", len(results_df))

    print("\nAll research experiments completed.")


# ==================================================
# 5. COMMAND-LINE INTERFACE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["train", "evaluate"],
        required=True
    )

    parser.add_argument(
        "--variant",
        choices=["all", "main", "matched", "certain"],
        default="all"
    )

    parser.add_argument(
        "--source",
        choices=["all", "mono", "poly"],
        default="all"
    )

    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=None
    )

    args = parser.parse_args()

    if args.stage == "evaluate":

        if (
            args.variant != "all"
            or args.source != "all"
            or args.seed is not None
        ):
            parser.error(
                "Final evaluation requires all formal runs."
            )

        evaluate_all()

        return

    variants = (
        VARIANTS
        if args.variant == "all"
        else [args.variant]
    )

    sources = (
        TECHNOLOGIES
        if args.source == "all"
        else [args.source]
    )

    seeds = (
        SEEDS
        if args.seed is None
        else [args.seed]
    )

    for variant in variants:

        for seed in seeds:

            for source in sources:

                train_source_model(
                    variant,
                    source,
                    seed
                )

    print("\nRequested training runs completed.")


if __name__ == "__main__":
    main()
