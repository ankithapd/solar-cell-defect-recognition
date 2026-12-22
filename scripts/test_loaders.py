
from pathlib import Path

import torch
import yaml

from src.data.loaders import build_source_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(
    PROJECT_ROOT / "configs/experiment.yaml",
    encoding="utf-8"
) as file:
    config = yaml.safe_load(file)


def main():

    torch.manual_seed(42)

    for technology in ["mono", "poly"]:

        print(f"\n=== {technology.upper()} DATASET ===")

        data = build_source_loaders(
            project_root=PROJECT_ROOT,
            config=config,
            source_type=technology,
            seed=42
        )

        train_loader = data["train_loader"]
        val_loader = data["val_loader"]

        print("Training images:", len(train_loader.dataset))
        print("Validation images:", len(val_loader.dataset))

        print("Training batches:", len(train_loader))
        print("Validation batches:", len(val_loader))

        print("Mean:", round(data["mean"], 6))
        print("Std:", round(data["std"], 6))

        print(
            "Positive weight:",
            round(data["pos_weight"].item(), 4)
        )

        images, labels = next(iter(train_loader))

        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

        assert images.shape == (32, 1, 128, 128)
        assert labels.shape == (32,)
        assert torch.isfinite(images).all()
        assert torch.all(
            (labels == 0) | (labels == 1)
        )
        assert data["std"] > 0

    print("\nAll DataLoader tests passed successfully.")


if __name__ == "__main__":
    main()
