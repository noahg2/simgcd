"""MNIST dataset wrapper for SimGCD-style training splits.

This module exposes an explicit dataset interface for generalized category
discovery with known/novel classes and partial labels on known classes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, TypedDict

import torch
from torch import Tensor
from torch.utils.data import Dataset
import torchvision
from torchvision.transforms import functional as tvf


LabelFractionSpec = float | dict[int, float]


class MnistGcdSample(TypedDict):
    """Single SimGCD training sample.

    Shapes:
    - image: depends on transform, typically [1, 28, 28] for MNIST tensors.
    """

    image: Tensor
    target: int
    observed_label: int
    is_labeled: bool
    is_known_class: bool
    index: int


class MnistGcdDataset(Dataset[MnistGcdSample]):
    """MNIST dataset with known/novel partition and partial known-class labels.

    Args:
        root: MNIST root directory.
        known_classes: Explicit known class IDs from {0..9}.
        labeled_fraction: Fraction for known-class supervision. Either a scalar
            applied per known class, or a per-class map.
        seed: RNG seed for deterministic label-mask sampling.
        train: Whether to use MNIST train split.
        download: Whether torchvision may download MNIST.
        transform: Transform applied by torchvision MNIST to images.
    """

    UNLABELED_SENTINEL = -1
    _VALID_MNIST_CLASSES = set(range(10))

    def __init__(
        self,
        root: str,
        known_classes: list[int],
        labeled_fraction: LabelFractionSpec,
        seed: int,
        train: bool,
        download: bool,
        transform: Callable[[Any], Tensor] | None,
    ) -> None:
        self._mnist = torchvision.datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=transform,
        )
        self._targets = torch.as_tensor(self._mnist.targets, dtype=torch.long)
        self._known_classes = self._validate_known_classes(known_classes)
        self._fraction_by_class = self._resolve_fraction_by_class(
            labeled_fraction=labeled_fraction, known_classes=self._known_classes
        )
        self._is_known_class = self._build_known_class_mask(
            targets=self._targets, known_classes=self._known_classes
        )
        self._is_labeled = self._build_labeled_mask(
            targets=self._targets,
            known_classes=self._known_classes,
            fraction_by_class=self._fraction_by_class,
            seed=seed,
        )

    def __len__(self) -> int:
        return len(self._mnist)

    def __getitem__(self, index: int) -> MnistGcdSample:
        image, target = self._mnist[index]
        if not isinstance(image, Tensor):
            image = tvf.pil_to_tensor(image).to(dtype=torch.float32) / 255.0
        target_int = int(target)
        is_known_class = bool(self._is_known_class[index].item())
        is_labeled = bool(self._is_labeled[index].item())
        observed_label = target_int if is_labeled else self.UNLABELED_SENTINEL
        return MnistGcdSample(
            image=image,
            target=target_int,
            observed_label=observed_label,
            is_labeled=is_labeled,
            is_known_class=is_known_class,
            index=index,
        )

    def get_split_stats(self) -> dict[str, Any]:
        """Return class and supervision summary for quick sanity checks."""
        per_class: dict[int, dict[str, int]] = {}
        total_labeled = 0
        total_known = 0
        for class_id in sorted(self._VALID_MNIST_CLASSES):
            class_mask = self._targets == class_id
            class_count = int(class_mask.sum().item())
            class_labeled = int((self._is_labeled & class_mask).sum().item())
            is_known = class_id in self._known_classes
            per_class[class_id] = {
                "count": class_count,
                "labeled_count": class_labeled,
                "is_known": is_known,
            }
            total_labeled += class_labeled
            if is_known:
                total_known += class_count

        return {
            "num_samples": int(self._targets.numel()),
            "known_classes": list(self._known_classes),
            "num_known_samples": total_known,
            "num_labeled_samples": total_labeled,
            "num_unlabeled_samples": int(self._targets.numel()) - total_labeled,
            "per_class": per_class,
        }

    @classmethod
    def _validate_known_classes(cls, known_classes: list[int]) -> list[int]:
        if len(known_classes) == 0:
            raise ValueError("known_classes must not be empty.")

        unknown = sorted(set(known_classes) - cls._VALID_MNIST_CLASSES)
        if unknown:
            raise ValueError(f"known_classes contains invalid IDs: {unknown}.")

        if len(set(known_classes)) != len(known_classes):
            raise ValueError("known_classes must not contain duplicates.")

        return sorted(known_classes)

    @staticmethod
    def _resolve_fraction_by_class(
        labeled_fraction: LabelFractionSpec, known_classes: list[int]
    ) -> dict[int, float]:
        if isinstance(labeled_fraction, float):
            if labeled_fraction < 0.0 or labeled_fraction > 1.0:
                raise ValueError("Scalar labeled_fraction must be in [0.0, 1.0].")
            return {class_id: labeled_fraction for class_id in known_classes}

        if not isinstance(labeled_fraction, dict):
            raise TypeError(
                "labeled_fraction must be float or dict[int, float], "
                f"got {type(labeled_fraction)!r}."
            )

        fraction_keys = set(labeled_fraction.keys())
        known_keys = set(known_classes)
        extra_keys = sorted(fraction_keys - known_keys)
        missing_keys = sorted(known_keys - fraction_keys)
        if extra_keys:
            raise ValueError(
                f"labeled_fraction dict has classes not in known_classes: {extra_keys}."
            )
        if missing_keys:
            raise ValueError(
                "labeled_fraction dict must define every known class. "
                f"Missing: {missing_keys}."
            )

        resolved: dict[int, float] = {}
        for class_id in known_classes:
            value = labeled_fraction[class_id]
            if value < 0.0 or value > 1.0:
                raise ValueError(
                    f"labeled_fraction[{class_id}] must be in [0.0, 1.0], got {value}."
                )
            resolved[class_id] = float(value)
        return resolved

    @staticmethod
    def _build_known_class_mask(targets: Tensor, known_classes: list[int]) -> Tensor:
        known_mask = torch.zeros(targets.shape[0], dtype=torch.bool)
        for class_id in known_classes:
            known_mask |= targets == class_id
        return known_mask

    @staticmethod
    def _build_labeled_mask(
        targets: Tensor,
        known_classes: list[int],
        fraction_by_class: Mapping[int, float],
        seed: int,
    ) -> Tensor:
        """Sample deterministic known-class labels for SimGCD training.

        SimGCD assumes labeled supervision on only a subset of known categories.
        We enforce class-conditional sampling so each known class gets the
        configured supervision ratio independently.
        """
        generator = torch.Generator()
        generator.manual_seed(seed)
        labeled_mask = torch.zeros(targets.shape[0], dtype=torch.bool)

        for class_id in known_classes:
            class_indices = torch.nonzero(targets == class_id, as_tuple=False).squeeze(1)
            class_count = int(class_indices.numel())
            class_fraction = fraction_by_class[class_id]
            labeled_count = int(math.floor(class_fraction * class_count))
            if labeled_count == 0:
                continue
            permutation = torch.randperm(class_count, generator=generator)
            chosen = class_indices[permutation[:labeled_count]]
            labeled_mask[chosen] = True

        return labeled_mask


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from torchvision.transforms import ToTensor

    dataset = MnistGcdDataset(
        root="./data",
        known_classes=[0, 1, 2, 3, 4],
        labeled_fraction={0: 0.5, 1: 0.5, 2: 0.3, 3: 0.3, 4: 0.1},
        seed=7,
        train=True,
        download=True,
        transform=ToTensor(),
    )
    stats = dataset.get_split_stats()
    print("Split summary:", {k: v for k, v in stats.items() if k != "per_class"})

    figure, axes = plt.subplots(nrows=3, ncols=3, figsize=(9, 9))
    for sample_index, axis in enumerate(axes.flat):
        sample = dataset[sample_index]
        image = sample["image"].squeeze(0)
        axis.imshow(image, cmap="gray")
        axis.set_title(
            (
                f"idx={sample['index']}  y={sample['target']}\n"
                f"obs={sample['observed_label']}  "
                f"known={sample['is_known_class']}  "
                f"labeled={sample['is_labeled']}"
            ),
            fontsize=9,
        )
        axis.axis("off")

    figure.suptitle("MnistGcdDataset Demo: 3x3 Sample Grid", fontsize=14)
    figure.tight_layout()
    plt.show()
