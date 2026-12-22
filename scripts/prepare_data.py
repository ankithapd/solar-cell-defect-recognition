
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import yaml

from PIL import Image
from sklearn.model_selection import train_test_split


# 1. PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

DATASET_DIR = PROJECT_ROOT / config["dataset"]["raw_dir"]
SPLITS_DIR = PROJECT_ROOT / config["dataset"]["splits_dir"]

SPLITS_DIR.mkdir(parents=True, exist_ok=True)


# 2. LOAD DATASET ANNOTATIONS

def load_annotations():

    label_files = list(DATASET_DIR.rglob("labels.csv"))

    if len(label_files) != 1:
        raise RuntimeError("Expected exactly one labels.csv file")

    labels_path = label_files[0]

    df = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=[
            "image_path",
            "defect_probability",
            "cell_type"
        ]
    )

    if df.isna().any().any():
        raise ValueError("Missing annotations detected")

    if df["image_path"].duplicated().any():
        raise ValueError("Duplicate image paths detected")

    threshold = config["dataset"]["defect_threshold"]

    df["label"] = (
        df["defect_probability"] >= threshold
    ).astype(int)

    df["is_uncertain"] = (
        np.isclose(df["defect_probability"], 1 / 3)
        | np.isclose(df["defect_probability"], 2 / 3)
    )

    return df, labels_path.parent


# 3. VALIDATE IMAGE INTEGRITY

def validate_images(df, image_root):

    hashes = []

    for relative_path in df["image_path"]:

        image_path = image_root / relative_path

        with Image.open(image_path) as img:
            img.load()

            if img.size != (300, 300) or img.mode != "L":
                raise ValueError(
                    f"Unexpected image format: {image_path}"
                )

            image_hash = hashlib.sha256(
                img.tobytes()
            ).hexdigest()

            hashes.append(image_hash)

    if pd.Series(hashes).duplicated().any():
        raise ValueError(
            "Duplicate image content detected. "
            "Resolve duplicates before splitting."
        )

    print("Image integrity validation passed.")


# 4. STRATIFIED DATASET SPLITTING

def split_dataset(df):

    dataset_config = config["dataset"]

    seed = dataset_config["split_seed"]
    test_ratio = dataset_config["test_ratio"]
    validation_ratio = dataset_config["validation_ratio"]

    all_splits = []

    for technology in ["mono", "poly"]:

        technology_df = df[
            df["cell_type"] == technology
        ].copy()

        development_df, test_df = train_test_split(
            technology_df,
            test_size=test_ratio,
            random_state=seed,
            stratify=technology_df["label"]
        )

        train_df, val_df = train_test_split(
            development_df,
            test_size=validation_ratio,
            random_state=seed,
            stratify=development_df["label"]
        )

        train_df = train_df.assign(split="train")
        val_df = val_df.assign(split="validation")
        test_df = test_df.assign(split="test")

        all_splits.extend([
            train_df,
            val_df,
            test_df
        ])

    return pd.concat(
        all_splits,
        ignore_index=True
    )


# 5. MAIN EXECUTION

def main():

    print("Preparing ELPV dataset...")

    df, image_root = load_annotations()

    validate_images(df, image_root)

    splits = split_dataset(df)

    assert len(splits) == len(df), "Images lost during splitting"

    assert splits["image_path"].is_unique, "Duplicate split entries"

    for (technology, split), subset in splits.groupby(
        ["cell_type", "split"]
    ):

        assert subset["label"].nunique() == 2, (
            f"Missing class in {technology}/{split}"
        )

        certain_subset = subset[~subset["is_uncertain"]]

        assert certain_subset["label"].nunique() == 2, (
            f"Missing certain class in {technology}/{split}"
        )

    output_path = SPLITS_DIR / "dataset_splits.csv"

    if output_path.exists():
        raise FileExistsError(
            "Dataset splits already exist. "
            "Do not overwrite fixed research splits."
        )

    splits.to_csv(output_path, index=False)

    print("\n=== DATASET SPLIT SUMMARY ===")

    print(pd.crosstab(
        splits["cell_type"],
        splits["split"],
        margins=True
    ))

    print("\n=== CLASS DISTRIBUTION ===")

    print(pd.crosstab(
        [splits["cell_type"], splits["split"]],
        splits["label"]
    ))

    print("\nDataset splits saved to:")
    print(output_path)

    print("\nDataset preparation completed successfully.")


if __name__ == "__main__":
    main()
