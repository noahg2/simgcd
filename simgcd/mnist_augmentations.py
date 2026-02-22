"""MNIST augmentation utilities for SimGCD-style two-view training.

SimGCD representation and classification objectives use two random views
of the same image (x_i, x_i'). This module builds a single stochastic
augmentation pipeline sampled independently per view.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from torch import Tensor
from torchvision.transforms import v2


@dataclass(frozen=True)
class MnistAugmentationConfig:
    """Explicit augmentation hyperparameters for MNIST pair views."""

    rotation_degrees: float
    translate_x_fraction: float
    translate_y_fraction: float
    scale_min: float
    scale_max: float
    shear_degrees: float
    blur_probability: float
    blur_kernel_size: int
    blur_sigma_min: float
    blur_sigma_max: float
    normalize_mean: float
    normalize_std: float


def _validate_config(config: MnistAugmentationConfig) -> None:
    if config.rotation_degrees < 0.0:
        raise ValueError("rotation_degrees must be non-negative.")
    if config.translate_x_fraction < 0.0 or config.translate_x_fraction > 1.0:
        raise ValueError("translate_x_fraction must be in [0.0, 1.0].")
    if config.translate_y_fraction < 0.0 or config.translate_y_fraction > 1.0:
        raise ValueError("translate_y_fraction must be in [0.0, 1.0].")
    if config.scale_min <= 0.0:
        raise ValueError("scale_min must be positive.")
    if config.scale_max < config.scale_min:
        raise ValueError("scale_max must be >= scale_min.")
    if config.shear_degrees < 0.0:
        raise ValueError("shear_degrees must be non-negative.")
    if config.blur_probability < 0.0 or config.blur_probability > 1.0:
        raise ValueError("blur_probability must be in [0.0, 1.0].")
    if config.blur_kernel_size <= 0 or (config.blur_kernel_size % 2) == 0:
        raise ValueError("blur_kernel_size must be a positive odd integer.")
    if config.blur_sigma_min <= 0.0:
        raise ValueError("blur_sigma_min must be positive.")
    if config.blur_sigma_max < config.blur_sigma_min:
        raise ValueError("blur_sigma_max must be >= blur_sigma_min.")
    if config.normalize_std <= 0.0:
        raise ValueError("normalize_std must be positive.")


def build_mnist_pair_transform(
    config: MnistAugmentationConfig,
) -> Callable[[Tensor], Tensor]:
    """Build one stochastic transform sampled independently for each view.

    The returned callable expects an MNIST tensor image with shape [1, 28, 28]
    and returns an augmented tensor with the same shape.
    """
    _validate_config(config)

    augment = v2.Compose(
        [
            v2.RandomAffine(
                degrees=config.rotation_degrees,
                translate=(config.translate_x_fraction, config.translate_y_fraction),
                scale=(config.scale_min, config.scale_max),
                shear=(-config.shear_degrees, config.shear_degrees),
            ),
            v2.RandomApply(
                transforms=[
                    v2.GaussianBlur(
                        kernel_size=config.blur_kernel_size,
                        sigma=(config.blur_sigma_min, config.blur_sigma_max),
                    )
                ],
                p=config.blur_probability,
            ),
            v2.Normalize(mean=[config.normalize_mean], std=[config.normalize_std]),
        ]
    )

    return augment


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import torch
    import torchvision
    from torchvision.transforms import v2 as transforms_v2

    pair_transform = build_mnist_pair_transform(
        MnistAugmentationConfig(
            rotation_degrees=15.0,
            translate_x_fraction=0.1,
            translate_y_fraction=0.1,
            scale_min=0.9,
            scale_max=1.1,
            shear_degrees=8.0,
            blur_probability=0.2,
            blur_kernel_size=3,
            blur_sigma_min=0.1,
            blur_sigma_max=1.0,
            normalize_mean=0.1307,
            normalize_std=0.3081,
        )
    )
    base_transform = transforms_v2.ToImage()
    to_dtype = transforms_v2.ToDtype(dtype=torch.float32, scale=True)
    mnist = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=lambda image: to_dtype(base_transform(image)),
    )

    figure, axes = plt.subplots(nrows=3, ncols=2, figsize=(6, 9))
    for row in range(3):
        image, _ = mnist[row]
        view_a = pair_transform(image).squeeze(0)
        view_b = pair_transform(image).squeeze(0)
        axes[row, 0].imshow(view_a, cmap="gray")
        axes[row, 1].imshow(view_b, cmap="gray")
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
        axes[row, 0].set_title(f"sample {row} - view_a")
        axes[row, 1].set_title(f"sample {row} - view_b")
    figure.tight_layout()
    plt.show()
