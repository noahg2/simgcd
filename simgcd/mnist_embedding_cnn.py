"""MNIST SimGCD model with explicit f, g, and C components."""

from __future__ import annotations

import torch
import torch.nn.functional as nnf
from torch import Tensor, nn


class SimGcdMnistModel(nn.Module):
    """SimGCD-style MNIST model with explicit backbone, projector, prototypes.

    Args:
        hidden_dim: Dimensionality of hidden features `h = f(x)`.
        projection_dim: Dimensionality of projector features `z = g(f(x))`.
        num_prototypes: Number of class prototypes `K` in `C = {c_1, ..., c_K}`.
    """

    def __init__(self, hidden_dim: int, projection_dim: int, num_prototypes: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if projection_dim <= 0:
            raise ValueError(
                f"projection_dim must be positive, got {projection_dim}."
            )
        if num_prototypes < 2:
            raise ValueError(
                f"num_prototypes must be at least 2, got {num_prototypes}."
            )

        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.num_prototypes = num_prototypes

        # Shape flow:
        # [B, 1, 28, 28] -> [B, 32, 14, 14] -> [B, 64, 7, 7] -> [B, hidden_dim]
        self.backbone_f = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.SiLU(),
            nn.Linear(256, hidden_dim),
        )

        # g consumes hidden features h=f(x) and outputs z=g(f(x)).
        self.projector_g = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

        # Section 4.2 prototypes C are learnable category vectors in hidden space.
        self.prototypes_c = nn.Parameter(torch.randn(num_prototypes, hidden_dim))

    def _validate_images(self, images: Tensor) -> None:
        if images.ndim != 4:
            raise ValueError(
                f"images must have rank 4 [B, 1, 28, 28], got shape {tuple(images.shape)}."
            )
        if images.shape[1] != 1:
            raise ValueError(
                f"images must have 1 channel for MNIST, got {images.shape[1]}."
            )
        if images.shape[2] != 28 or images.shape[3] != 28:
            raise ValueError(
                "images must have spatial size 28x28 for MNIST, "
                f"got {images.shape[2]}x{images.shape[3]}."
            )

    def _validate_hidden_features(self, hidden_features: Tensor, name: str) -> None:
        if hidden_features.ndim != 2:
            raise ValueError(
                f"{name} must have shape [B, hidden_dim], got {tuple(hidden_features.shape)}."
            )
        if hidden_features.shape[1] != self.hidden_dim:
            raise ValueError(
                f"{name} feature dim must equal hidden_dim={self.hidden_dim}, "
                f"got {hidden_features.shape[1]}."
            )

    def forward_backbone(self, images: Tensor) -> Tensor:
        """Return hidden features h=f(x) used by classification objectives."""
        self._validate_images(images)
        return self.backbone_f(images)

    def forward_projector(self, hidden_features: Tensor) -> Tensor:
        """Return projection features z=g(f(x)) used by representation objectives."""
        self._validate_hidden_features(hidden_features, name="hidden_features")
        return self.projector_g(hidden_features)

    def forward_prototypes(self, hidden_features: Tensor) -> Tensor:
        """Return prototype cosine logits for Eq. (3)-style classification.

        Args:
            hidden_features: Hidden features `h` with shape `[B, hidden_dim]`.
        """
        self._validate_hidden_features(hidden_features, name="hidden_features")
        hidden_norm = nnf.normalize(hidden_features, dim=1)
        prototypes_norm = nnf.normalize(self.prototypes_c, dim=1)
        return hidden_norm @ prototypes_norm.transpose(0, 1)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(h, z)` where `h=f(x)` and `z=g(f(x))`."""
        hidden_features = self.forward_backbone(images)
        projected_features = self.forward_projector(hidden_features)
        return hidden_features, projected_features


if __name__ == "__main__":
    torch.manual_seed(0)
    model = SimGcdMnistModel(hidden_dim=128, projection_dim=64, num_prototypes=10)
    batch = torch.randn(4, 1, 28, 28)
    hidden, projected = model(batch)
    logits = model.forward_prototypes(hidden)
    print("input shape:", tuple(batch.shape))
    print("hidden shape h=f(x):", tuple(hidden.shape))
    print("projected shape z=g(f(x)):", tuple(projected.shape))
    print("prototype matrix shape C:", tuple(model.prototypes_c.shape))
    print("prototype logits shape:", tuple(logits.shape))
