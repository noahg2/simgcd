"""Single-step InfoNCE pretraining computation for SimGCD backbone/projector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as nnf
from torch import Tensor

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.representation_losses import unsupervised_representation_loss
from simgcd.training_config import SimGcdPretrainLossConfig


@dataclass(frozen=True)
class SimGcdPretrainLossBreakdown:
    """Batch-level InfoNCE outputs for representation pretraining."""

    loss_representation: Tensor
    batch_size: int


def _require_tensor(batch: Mapping[str, Tensor | int | bool], key: str) -> Tensor:
    value = batch.get(key)
    if not isinstance(value, Tensor):
        raise TypeError(f"batch['{key}'] must be a Tensor, got {type(value)!r}.")
    return value


def _validate_views(view_a: Tensor, view_b: Tensor) -> None:
    if view_a.ndim != 4:
        raise ValueError(f"view_a must have shape [B, 1, 28, 28], got {tuple(view_a.shape)}.")
    if view_b.ndim != 4:
        raise ValueError(f"view_b must have shape [B, 1, 28, 28], got {tuple(view_b.shape)}.")
    if view_a.shape != view_b.shape:
        raise ValueError(
            f"view_a and view_b must have identical shape, got {tuple(view_a.shape)} "
            f"vs {tuple(view_b.shape)}."
        )
    if view_a.shape[0] <= 1:
        raise ValueError(
            "batch size must be > 1 because two-view InfoNCE needs cross-sample negatives."
        )


def compute_pretrain_loss(
    model: SimGcdMnistModel,
    batch: Mapping[str, Tensor | int | bool],
    loss_config: SimGcdPretrainLossConfig,
) -> SimGcdPretrainLossBreakdown:
    """Compute section-4.1 unsupervised representation objective (Eq. 1).

    Pretraining optimizes only the representation branch:
    - h = f(x) from backbone.
    - z = g(h) from projector.
    - L_u^r(z, z') via two-view InfoNCE over the full batch.
    """
    view_a = _require_tensor(batch, "view_a")
    view_b = _require_tensor(batch, "view_b")
    _validate_views(view_a=view_a, view_b=view_b)

    device = model.prototypes_c.device
    view_a = view_a.to(device=device)
    view_b = view_b.to(device=device)

    _, projected_a = model(view_a)
    _, projected_b = model(view_b)
    z_a = nnf.normalize(projected_a, dim=1)
    z_b = nnf.normalize(projected_b, dim=1)
    loss_u_rep = unsupervised_representation_loss(
        z=z_a,
        z_prime=z_b,
        temperature_u=loss_config.temperature_u,
    )
    return SimGcdPretrainLossBreakdown(
        loss_representation=loss_u_rep,
        batch_size=int(view_a.shape[0]),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    model_demo = SimGcdMnistModel(hidden_dim=64, projection_dim=32, num_prototypes=10)
    batch_demo = {
        "view_a": torch.randn(8, 1, 28, 28),
        "view_b": torch.randn(8, 1, 28, 28),
    }
    loss_cfg_demo = SimGcdPretrainLossConfig(temperature_u=0.07)
    breakdown_demo = compute_pretrain_loss(
        model=model_demo,
        batch=batch_demo,
        loss_config=loss_cfg_demo,
    )
    print("loss_representation:", float(breakdown_demo.loss_representation.item()))
    print("batch_size:", breakdown_demo.batch_size)
