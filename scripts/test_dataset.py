from pathlib import Path

import yaml

from src.data.dataset import ELPVDataset
from src.data.transforms import get_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]

with open(
    PROJECT_ROOT / "configs/experiment.yaml",
    encoding="utf-8"
) as file:
    config = yaml.safe_load(file)

manifest_path = (
    PROJECT_ROOT
    / config["dataset"]["splits_dir"]
    / "dataset_splits.csv"
)

dataset_dir = (
    PROJECT_ROOT
    / config["dataset"]["raw_dir"]
)

labels_path = next(
    dataset_dir.rglob("labels.csv")
)

image_root = labels_path.parent

transform = get_transforms(
    image_size=config["dataset"]["image_size"],
    training=False
)

dataset = ELPVDataset(
    manifest_path=manifest_path,
    image_root=image_root,
    cell_type="mono",
    split="train",
    transform=transform
)

image, label = dataset[0]

print("Dataset size:", len(dataset))
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Minimum pixel:", image.min().item())
print("Maximum pixel:", image.max().item())
print("Label:", label.item())
print("Label dtype:", label.dtype)

assert len(dataset) == 687
assert image.shape == (1, 128, 128)
assert 0 <= image.min() <= image.max() <= 1
assert label.item() in [0, 1]

print("\nDataset test passed successfully.")