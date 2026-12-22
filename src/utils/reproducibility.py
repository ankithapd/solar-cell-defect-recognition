import random

import numpy as np
import torch


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_name="auto"):

    if device_name == "auto":

        return torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(device_name)

# Why is reproducibility important?
# Neural network training involves randomness in several areas:
# - Initial model weights.
# - Training image shuffling.
# - Random image augmentation.
# - Dropout.