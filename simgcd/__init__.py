"""Core SimGCD modules."""

from .mnist_augmentations import MnistAugmentationConfig, build_mnist_pair_transform
from .mnist_gcd_dataset import LabelFractionSpec, MnistGcdDataset, MnistGcdSample
from .mnist_embedding_cnn import SimGcdMnistModel
from .representation_losses import (
    supervised_representation_loss,
    unsupervised_representation_loss,
)

__all__ = [
    "LabelFractionSpec",
    "MnistAugmentationConfig",
    "SimGcdMnistModel",
    "MnistGcdDataset",
    "MnistGcdSample",
    "build_mnist_pair_transform",
    "supervised_representation_loss",
    "unsupervised_representation_loss",
]
