
import numpy as np
import torch


def generate_predictions(
    model,
    loader,
    device
):

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            logits = model(images)

            probabilities = torch.sigmoid(logits)

            all_labels.append(
                labels.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if not all_labels:
        raise ValueError("Empty prediction loader.")

    return (
        np.concatenate(all_labels),
        np.concatenate(all_probabilities)
    )
