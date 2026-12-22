from torchvision import transforms


def get_transforms(
    image_size=128,
    training=False,
    mean=None,
    std=None
):

    operations = [
        transforms.Resize(
            (image_size, image_size),
            antialias=True
        )
    ]

    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5)
        ])

    operations.append(transforms.ToTensor())

    if (mean is None) != (std is None):
        raise ValueError(
            "Mean and std must be provided together."
        )

    if mean is not None:
        operations.append(
            transforms.Normalize(
                mean=[mean],
                std=[std]
            )
        )

    return transforms.Compose(operations)