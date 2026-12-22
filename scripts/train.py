
from pathlib import Path
import argparse

import pandas as pd
import torch
import yaml

from torch import nn

from src.models.baseline_cnn import BaselineCNN

from src.data.loaders import build_source_loaders

from src.training.engine import fit

from src.utils.reproducibility import (
    set_seed,
    get_device
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["mono", "poly"],
        default="mono"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    with open(
        PROJECT_ROOT / "configs/experiment.yaml",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    set_seed(args.seed)

    device = get_device(
        config["training"]["device"]
    )

    print("=== PILOT TRAINING CONFIGURATION ===")
    print("Source technology:", args.source)
    print("Random seed:", args.seed)
    print("Device:", device)
    print("Epochs:", args.epochs)

    print("\nPreparing training data...")

    data = build_source_loaders(
        project_root=PROJECT_ROOT,
        config=config,
        source_type=args.source,
        seed=args.seed
    )

    model_config = config["model"]

    model = BaselineCNN(
        input_channels=model_config["input_channels"],
        convolution_channels=(
            model_config["convolution_channels"]
        ),
        dropout=model_config["dropout"]
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=data["pos_weight"].to(device)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    print("\nStarting training...\n")

    result = fit(
        model=model,
        train_loader=data["train_loader"],
        val_loader=data["val_loader"],
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        patience=(
            config["training"]["early_stopping_patience"]
        )
    )

    run_name = (
        f"pilot_{args.source}_"
        f"seed{args.seed}_epochs{args.epochs}"
    )

    checkpoint_dir = (
        PROJECT_ROOT
        / config["results"]["checkpoints_dir"]
    )

    metrics_dir = (
        PROJECT_ROOT
        / config["results"]["metrics_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_path = (
        checkpoint_dir / f"{run_name}.pt"
    )

    checkpoint = {
        "model_state_dict": {
            name: value.detach().cpu()
            for name, value in
            model.state_dict().items()
        },
        "model_config": model_config,
        "source_type": args.source,
        "seed": args.seed,
        "mean": data["mean"],
        "std": data["std"],
        "pos_weight": data["pos_weight"].item(),
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"]
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    history_path = (
        metrics_dir / f"{run_name}_history.csv"
    )

    pd.DataFrame(
        result["history"]
    ).to_csv(
        history_path,
        index=False
    )

    print("\nCheckpoint saved:")
    print(checkpoint_path)

    print("\nTraining history saved:")
    print(history_path)

    print("\nPilot training completed successfully.")


if __name__ == "__main__":
    main()
