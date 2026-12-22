
from pathlib import Path

import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader

from src.models.baseline_cnn import BaselineCNN

from src.data.dataset import ELPVDataset
from src.data.transforms import get_transforms
from src.data.loaders import get_dataset_paths

from src.evaluation.predict import generate_predictions
from src.evaluation.metrics import calculate_metrics
from src.evaluation.threshold import find_best_threshold

from src.utils.reproducibility import get_device


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    with open(
        PROJECT_ROOT / "configs/experiment.yaml",
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    device = get_device(
        config["training"]["device"]
    )

    checkpoint_path = (
        PROJECT_ROOT
        / config["results"]["checkpoints_dir"]
        / "pilot_mono_seed42_epochs2.pt"
    )

    print("Loading pilot model...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model_config = checkpoint["model_config"]

    model = BaselineCNN(
        input_channels=model_config["input_channels"],
        convolution_channels=(
            model_config["convolution_channels"]
        ),
        dropout=model_config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    manifest_path, image_root = get_dataset_paths(
        PROJECT_ROOT,
        config
    )

    transform = get_transforms(
        image_size=config["dataset"]["image_size"],
        training=False,
        mean=checkpoint["mean"],
        std=checkpoint["std"]
    )

    validation_dataset = ELPVDataset(
        manifest_path=manifest_path,
        image_root=image_root,
        cell_type=checkpoint["source_type"],
        split="validation",
        transform=transform
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )

    print("Generating validation predictions...")

    labels, probabilities = generate_predictions(
        model=model,
        loader=validation_loader,
        device=device
    )

    assert len(labels) == 172
    assert len(probabilities) == 172

    print("\n=== DEFAULT THRESHOLD (0.5) ===")

    default_metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=0.5
    )

    for key, value in default_metrics.items():
        print(f"{key}: {value:.4f}")

    best_threshold, threshold_results = (
        find_best_threshold(
            labels,
            probabilities
        )
    )

    print("\n=== OPTIMIZED THRESHOLD ===")
    print("Best threshold:", round(best_threshold, 4))

    optimized_metrics = calculate_metrics(
        labels,
        probabilities,
        threshold=best_threshold
    )

    for key, value in optimized_metrics.items():
        print(f"{key}: {value:.4f}")

    metrics_dir = (
        PROJECT_ROOT
        / config["results"]["metrics_dir"]
    )

    comparison = pd.DataFrame([
        {
            "method": "default",
            **default_metrics
        },
        {
            "method": "optimized",
            **optimized_metrics
        }
    ])

    comparison.to_csv(
        metrics_dir / "pilot_validation_metrics.csv",
        index=False
    )

    pd.DataFrame(threshold_results).to_csv(
        metrics_dir / "pilot_threshold_analysis.csv",
        index=False
    )

    print("\nEvaluation results saved successfully.")
    print("Pilot evaluation completed.")


if __name__ == "__main__":
    main()
