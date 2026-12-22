
from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ELPVDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        image_root,
        cell_type,
        split,
        transform=None,
        certain_only=False
    ):

        if cell_type not in ["mono", "poly"]:
            raise ValueError("Invalid cell technology.")

        if split not in ["train", "validation", "test"]:
            raise ValueError("Invalid dataset split.")

        self.image_root = Path(image_root)

        self.transform = (
            transform
            if transform is not None
            else transforms.ToTensor()
        )

        # Load the fixed dataset manifest
        df = pd.read_csv(
            manifest_path,
            dtype={"is_uncertain": "bool"}
        )

        # Filter by technology and split
        df = df[
            (df["cell_type"] == cell_type)
            & (df["split"] == split)
        ]

        # Optional sensitivity analysis
        if certain_only:
            df = df[~df["is_uncertain"]]

        self.df = df.reset_index(drop=True)

        if self.df.empty:
            raise ValueError(
                "No images match the dataset filters."
            )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = (
            self.image_root / row["image_path"]
        )

        with Image.open(image_path) as img:
            image = img.convert("L")

        image = self.transform(image)

        label = torch.tensor(
            row["label"],
            dtype=torch.float32
        )

        return image, label

# Understanding the Dataset class
# PyTorch requires two essential methods when implementing a custom Dataset.

# Method	    Responsibility
# __init__()	Initialize and filter the dataset
# __len__()	    Return the total number of samples
# __getitem__()	Retrieve and transform one sample