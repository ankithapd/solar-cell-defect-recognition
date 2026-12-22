
import torch
from torch.utils.data import DataLoader


def calculate_normalization_stats(dataset):

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    pixel_sum = 0.0
    pixel_squared_sum = 0.0
    total_pixels = 0

    for images, _ in loader:

        images = images.double()

        pixel_sum += images.sum().item()

        pixel_squared_sum += (
            images.square().sum().item()
        )

        total_pixels += images.numel()

    if total_pixels == 0:
        raise ValueError("Dataset contains no pixels.")

    mean = pixel_sum / total_pixels

    variance = (
        pixel_squared_sum / total_pixels
    ) - mean ** 2

    std = max(variance, 0.0) ** 0.5

    if std <= 0:
        raise ValueError("Invalid standard deviation.")

    return mean, std


def calculate_pos_weight(dataset):

    labels = dataset.df["label"]

    negative_count = int((labels == 0).sum())
    positive_count = int((labels == 1).sum())

    if negative_count == 0 or positive_count == 0:
        raise ValueError("Both classes are required.")

    pos_weight = negative_count / positive_count

    return torch.tensor(
        [pos_weight],
        dtype=torch.float32
    )
