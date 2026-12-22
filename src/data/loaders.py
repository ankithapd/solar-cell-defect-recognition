
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from src.data.dataset import ELPVDataset
from src.data.transforms import get_transforms
from src.data.statistics import (
    calculate_normalization_stats,
    calculate_pos_weight
)


def get_dataset_paths(project_root, config):

    project_root = Path(project_root)

    manifest_path = (
        project_root
        / config["dataset"]["splits_dir"]
        / "dataset_splits.csv"
    )

    dataset_dir = (
        project_root
        / config["dataset"]["raw_dir"]
    )

    label_files = list(
        dataset_dir.rglob("labels.csv")
    )

    if len(label_files) != 1:
        raise RuntimeError(
            "Expected exactly one labels.csv file."
        )

    image_root = label_files[0].parent

    return manifest_path, image_root


def build_source_loaders(
    project_root,
    config,
    source_type,
    seed=42,
    certain_only=False,
    train_size=None
):

    manifest_path, image_root = get_dataset_paths(
        project_root,
        config
    )

    image_size = config["dataset"]["image_size"]
    batch_size = config["training"]["batch_size"]

    # Deterministic preprocessing for statistics
    base_transform = get_transforms(
        image_size=image_size,
        training=False
    )

    train_dataset = ELPVDataset(
        manifest_path=manifest_path,
        image_root=image_root,
        cell_type=source_type,
        split="train",
        transform=base_transform,
        certain_only=certain_only
    )

    # Optional equal-training-size experiment
    if train_size is not None:

        if train_size > len(train_dataset):
            raise ValueError(
                "Requested training size exceeds dataset."
            )

        if train_size < len(train_dataset):

            selected, _ = train_test_split(
                train_dataset.df,
                train_size=train_size,
                random_state=config["dataset"]["split_seed"],
                stratify=train_dataset.df["label"]
            )

            train_dataset.df = selected.reset_index(
                drop=True
            )
            
    # Calculate statistics using training data only
    mean, std = calculate_normalization_stats(
        train_dataset
    )

    pos_weight = calculate_pos_weight(
        train_dataset
    )

    # Enable augmentation and normalization
    train_dataset.transform = get_transforms(
        image_size=image_size,
        training=True,
        mean=mean,
        std=std
    )

    eval_transform = get_transforms(
        image_size=image_size,
        training=False,
        mean=mean,
        std=std
    )

    val_dataset = ELPVDataset(
        manifest_path=manifest_path,
        image_root=image_root,
        cell_type=source_type,
        split="validation",
        transform=eval_transform,
        certain_only=certain_only
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "mean": mean,
        "std": std,
        "pos_weight": pos_weight
    }


def build_test_loader(
    project_root,
    config,
    target_type,
    mean,
    std,
    certain_only=False
):

    manifest_path, image_root = get_dataset_paths(
        project_root,
        config
    )

    test_transform = get_transforms(
        image_size=config["dataset"]["image_size"],
        training=False,
        mean=mean,
        std=std
    )

    test_dataset = ELPVDataset(
        manifest_path=manifest_path,
        image_root=image_root,
        cell_type=target_type,
        split="test",
        transform=test_transform,
        certain_only=certain_only
    )

    return DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0
    )
