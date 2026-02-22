"""MNIST embedding backbone for SimGCD experiments.

This module provides a simple CNN encoder that maps MNIST images to embedding
vectors used by downstream SimGCD objectives.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MnistEmbeddingCnn(nn.Module):
    """CNN encoder that maps `[B, 1, 28, 28]` images to `[B, embedding_dim]`.

    Args:
        embedding_dim: Size of final embedding vector.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError(
                f"embedding_dim must be positive, got {embedding_dim}."
            )
        self.embedding_dim = embedding_dim

        # Shape flow:
        # [B, 1, 28, 28] -> [B, 32, 14, 14] -> [B, 64, 7, 7] -> [B, embedding_dim]
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.SiLU(),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Return embeddings for MNIST image batches.

        Args:
            images: Input tensor of shape `[B, 1, 28, 28]`.
        """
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

        features = self.feature_extractor(images)
        return self.projection(features)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = MnistEmbeddingCnn(embedding_dim=128)
    batch = torch.randn(4, 1, 28, 28)
    embeddings = model(batch)
    print("input shape:", tuple(batch.shape))
    print("embedding shape:", tuple(embeddings.shape))
    print("embedding dtype:", embeddings.dtype)
    print("mean L2 norm:", embeddings.norm(dim=1).mean().item())
