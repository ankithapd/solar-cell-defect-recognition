
from pathlib import Path

import torch
import yaml

from torch import nn

from src.models.baseline_cnn import BaselineCNN
from src.data.loaders import build_source_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():

    torch.manual_seed(42)

    with open(
        PROJECT_ROOT / "configs/experiment.yaml",
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    model_config = config["model"]

    model = BaselineCNN(
        input_channels=model_config["input_channels"],
        convolution_channels=model_config["convolution_channels"],
        dropout=model_config["dropout"]
    )

    print("=== MODEL ARCHITECTURE ===")
    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n=== MODEL PARAMETERS ===")
    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    print("\n=== LOADING TRAINING DATA ===")

    data = build_source_loaders(
        project_root=PROJECT_ROOT,
        config=config,
        source_type="mono",
        seed=42
    )

    images, labels = next(
        iter(data["train_loader"])
    )

    print("\n=== FORWARD PASS ===")

    model.train()

    logits = model(images)

    probabilities = torch.sigmoid(logits)

    print("Input shape:", images.shape)
    print("Output shape:", logits.shape)
    print("Label shape:", labels.shape)

    assert logits.shape == labels.shape
    assert torch.isfinite(logits).all()

    print("\nFirst five probabilities:")

    print(probabilities[:5].detach())

    print("\n=== LOSS CALCULATION ===")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=data["pos_weight"]
    )

    loss = criterion(logits, labels)

    print("Loss:", loss.item())

    assert torch.isfinite(loss)

    print("\n=== BACKPROPAGATION TEST ===")

    model.zero_grad()

    loss.backward()

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )

            assert torch.isfinite(parameter.grad).all(), (
                f"Invalid gradient: {name}"
            )

    print("Gradient calculation successful.")

    print("\n=== SINGLE IMAGE TEST ===")

    model.eval()

    with torch.no_grad():

        single_output = model(images[:1])

    assert single_output.shape == (1,)

    print("Single image output:", single_output.shape)

    print("\nAll CNN tests passed successfully.")


if __name__ == "__main__":
    main()
