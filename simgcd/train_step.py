"""Single-step SimGCD loss computation for MNIST.

This module maps the paper's section-4 objective into one inspectable unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as nnf
from torch import Tensor

from simgcd.classification_losses import (
    compute_unsupervised_classification_loss_breakdown,
    supervised_classification_loss,
)
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.representation_losses import (
    supervised_representation_loss,
    unsupervised_representation_loss,
)
from simgcd.training_config import SimGcdLossConfig


@dataclass(frozen=True)
class SimGcdLossBreakdown:
    """All scalar losses produced by one training step."""

    loss_total: Tensor
    loss_representation: Tensor
    loss_classification: Tensor
    loss_unsupervised_representation: Tensor
    loss_supervised_representation: Tensor
    loss_unsupervised_classification: Tensor
    loss_unsupervised_classification_weighted: Tensor
    loss_supervised_classification: Tensor
    loss_entropy: Tensor
    batch_size: int
    labeled_count: int


def _require_tensor(
    batch: Mapping[str, Tensor | int | bool],
    key: str,
) -> Tensor:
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


def _validate_observed_labels(
    observed_label: Tensor,
    is_labeled: Tensor,
) -> None:
    if observed_label.ndim != 1:
        raise ValueError(
            "observed_label must have shape [B], "
            f"got {tuple(observed_label.shape)}."
        )
    if is_labeled.ndim != 1:
        raise ValueError(f"is_labeled must have shape [B], got {tuple(is_labeled.shape)}.")
    if observed_label.shape[0] != is_labeled.shape[0]:
        raise ValueError(
            "observed_label and is_labeled must have the same batch size, got "
            f"{observed_label.shape[0]} vs {is_labeled.shape[0]}."
        )
    if observed_label.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError(
            "observed_label must have an integer dtype, got "
            f"{observed_label.dtype}."
        )
    labeled_with_invalid_target = is_labeled & (observed_label < 0)
    if bool(labeled_with_invalid_target.any().item()):
        raise ValueError(
            "observed_label contains negative values for entries where is_labeled is True."
        )


def compute_simgcd_losses(
    model: SimGcdMnistModel,
    batch: Mapping[str, Tensor | int | bool],
    loss_config: SimGcdLossConfig,
) -> SimGcdLossBreakdown:
    """Compute Eq. (1)-(4) losses for one mini-batch.

    Expected batch tensors:
    - view_a, view_b: [B, 1, 28, 28]
    - observed_label: [B], integer labels with -1 for unlabeled entries
    - is_labeled: [B], boolean/integer mask for supervised subset B^l
    """
    view_a = _require_tensor(batch, "view_a")
    view_b = _require_tensor(batch, "view_b")
    observed_label = _require_tensor(batch, "observed_label")
    is_labeled = _require_tensor(batch, "is_labeled")

    _validate_views(view_a=view_a, view_b=view_b)

    device = model.prototypes_c.device
    view_a = view_a.to(device=device)
    view_b = view_b.to(device=device)
    observed_label = observed_label.to(device=device)
    is_labeled = is_labeled.to(device=device, dtype=torch.bool)
    _validate_observed_labels(observed_label=observed_label, is_labeled=is_labeled)

    hidden_a, projected_a = model(view_a)
    hidden_b, projected_b = model(view_b)

    # Eq. (1)/(2): representation losses use projector outputs z=g(f(x))
    # with l2-normalized features.
    z_a = nnf.normalize(projected_a, dim=1)
    z_b = nnf.normalize(projected_b, dim=1)
    loss_u_rep = unsupervised_representation_loss(
        z=z_a,
        z_prime=z_b,
        temperature_u=loss_config.temperature_u,
    )

    labeled_indices = torch.nonzero(is_labeled, as_tuple=False).squeeze(1)
    labeled_count = int(labeled_indices.numel())
    labels_labeled = observed_label[labeled_indices].to(dtype=torch.long)

    if labeled_count == 0:
        loss_s_rep = torch.zeros((), device=device, dtype=loss_u_rep.dtype)
        loss_s_cls = torch.zeros((), device=device, dtype=loss_u_rep.dtype)
    else:
        loss_s_rep = supervised_representation_loss(
            z_labeled=z_a[labeled_indices],
            z_labeled_prime=z_b[labeled_indices],
            labels_labeled=labels_labeled,
            temperature_c=loss_config.temperature_c,
        )
        # Eq. (4) supervised term on labelled subset B^l with ground-truth y.
        loss_s_cls = supervised_classification_loss(
            hidden_features_view_a_labeled=hidden_a[labeled_indices],
            hidden_features_view_b_labeled=hidden_b[labeled_indices],
            prototypes=model.prototypes_c,
            labels_labeled=labels_labeled,
            temperature_s=loss_config.temperature_s,
        )

    # Eq. (3)/(4): classification uses backbone features h=f(x) and prototypes C.
    unsupervised_cls_breakdown = compute_unsupervised_classification_loss_breakdown(
        hidden_features_view_a=hidden_a,
        hidden_features_view_b=hidden_b,
        prototypes=model.prototypes_c,
        temperature_s=loss_config.temperature_s,
        temperature_t=loss_config.temperature_t,
        entropy_weight=loss_config.entropy_weight,
    )
    loss_u_cls = unsupervised_cls_breakdown.distillation_loss
    loss_entropy = unsupervised_cls_breakdown.entropy_loss
    loss_u_cls_weighted = unsupervised_cls_breakdown.loss_total

    lambda_balance = loss_config.lambda_balance
    loss_rep = (1.0 - lambda_balance) * loss_u_rep + lambda_balance * loss_s_rep
    loss_cls = (1.0 - lambda_balance) * loss_u_cls_weighted + lambda_balance * loss_s_cls
    loss_total = loss_rep + loss_cls

    return SimGcdLossBreakdown(
        loss_total=loss_total,
        loss_representation=loss_rep,
        loss_classification=loss_cls,
        loss_unsupervised_representation=loss_u_rep,
        loss_supervised_representation=loss_s_rep,
        loss_unsupervised_classification=loss_u_cls,
        loss_unsupervised_classification_weighted=loss_u_cls_weighted,
        loss_supervised_classification=loss_s_cls,
        loss_entropy=loss_entropy,
        batch_size=int(view_a.shape[0]),
        labeled_count=labeled_count,
    )


if __name__ == "__main__":
    torch.manual_seed(0)

    model = SimGcdMnistModel(hidden_dim=64, projection_dim=32, num_prototypes=10)
    batch_size = 8
    targets = torch.randint(0, 10, (batch_size,), dtype=torch.long)
    is_labeled = torch.tensor([True, True, False, True, False, False, True, False])
    observed = torch.full((batch_size,), -1, dtype=torch.long)
    observed[is_labeled] = targets[is_labeled]

    batch = {
        "view_a": torch.randn(batch_size, 1, 28, 28),
        "view_b": torch.randn(batch_size, 1, 28, 28),
        "observed_label": observed,
        "is_labeled": is_labeled,
    }
    config = SimGcdLossConfig(
        lambda_balance=0.35,
        temperature_u=1.0,
        temperature_c=0.07,
        temperature_s=0.1,
        temperature_t=0.07,
        entropy_weight=0.1,
    )

    losses = compute_simgcd_losses(model=model, batch=batch, loss_config=config)
    print("total:", float(losses.loss_total.item()))
    print("rep:", float(losses.loss_representation.item()))
    print("cls:", float(losses.loss_classification.item()))
    print("u_cls_raw:", float(losses.loss_unsupervised_classification.item()))
    print("entropy_raw:", float(losses.loss_entropy.item()))
    print("batch_size:", losses.batch_size, "labeled_count:", losses.labeled_count)
