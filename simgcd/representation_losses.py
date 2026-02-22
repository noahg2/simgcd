"""Representation losses from SimGCD section 4.1.

This module implements the two representation objectives described in section
4.1 of the SimGCD paper:
- Unsupervised contrastive representation loss on all samples.
- Supervised contrastive representation loss on labeled samples.
"""

from __future__ import annotations

import torch
from torch import Tensor


_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}


def _validate_embedding_pair(
    first: Tensor,
    second: Tensor,
    first_name: str,
    second_name: str,
) -> None:
    if first.ndim != 2:
        raise ValueError(
            f"{first_name} must have shape [B, D], got {tuple(first.shape)}."
        )
    if second.ndim != 2:
        raise ValueError(
            f"{second_name} must have shape [B, D], got {tuple(second.shape)}."
        )
    if first.shape != second.shape:
        raise ValueError(
            f"{first_name} and {second_name} must match in shape, got "
            f"{tuple(first.shape)} vs {tuple(second.shape)}."
        )
    if first.shape[0] <= 0 or first.shape[1] <= 0:
        raise ValueError(
            f"{first_name} and {second_name} must have positive dimensions, got "
            f"{tuple(first.shape)}."
        )


def _validate_positive_temperature(name: str, temperature: float) -> None:
    if temperature <= 0.0:
        raise ValueError(f"{name} must be positive, got {temperature}.")


def unsupervised_representation_loss(
    z: Tensor,
    z_prime: Tensor,
    temperature_u: float,
) -> Tensor:
    """Compute SimGCD section 4.1 unsupervised representation loss.

    This implements the paper's Eq. (1)-style objective:
    - anchors: `z[i]`
    - positives: paired augmented view `z_prime[i]`
    - denominator: all other samples in `z_prime` with `n != i`

    Assumption:
    - `z` and `z_prime` are already projector outputs and L2-normalized.

    Args:
        z: Anchor embeddings with shape `[B, D]`.
        z_prime: Paired-view embeddings with shape `[B, D]`.
        temperature_u: Temperature `tau_u`.
    """
    _validate_embedding_pair(z, z_prime, first_name="z", second_name="z_prime")
    _validate_positive_temperature("temperature_u", temperature_u)

    batch_size = z.shape[0]
    if batch_size < 2:
        raise ValueError(
            "unsupervised_representation_loss requires batch size >= 2 "
            "because denominator uses n != i."
        )

    logits = (z @ z_prime.transpose(0, 1)) / temperature_u
    losses: list[Tensor] = []
    for anchor_index in range(batch_size):
        anchor_logits = logits[anchor_index]
        positive_logit = anchor_logits[anchor_index]
        denominator_mask = torch.ones(batch_size, dtype=torch.bool, device=z.device)
        denominator_mask[anchor_index] = False
        log_denominator = torch.logsumexp(anchor_logits[denominator_mask], dim=0)
        losses.append(-positive_logit + log_denominator)

    return torch.stack(losses).mean()


def supervised_representation_loss(
    z_labeled: Tensor,
    z_labeled_prime: Tensor,
    labels_labeled: Tensor,
    temperature_c: float,
) -> Tensor:
    """Compute SimGCD section 4.1 supervised representation loss.

    This implements the paper's Eq. (2)-style supervised contrastive objective
    over the labeled subset:
    - anchors: labeled embeddings `z_labeled[i]`
    - positives for anchor i: all `q` with same class label and `q != i`
    - denominator for anchor i: all labeled samples in `z_labeled_prime` with `n != i`
    - per-anchor average over positives by `1 / |N_i|`

    Assumptions:
    - `z_labeled` and `z_labeled_prime` are already projector outputs and
      L2-normalized.
    - `labels_labeled` correspond exactly to rows of the labeled tensors.

    Edge case policy:
    - Anchors with no positives (`|N_i| = 0`) are skipped.
    - If all anchors are skipped, the function returns scalar zero.

    Args:
        z_labeled: Labeled anchor embeddings with shape `[B_l, D]`.
        z_labeled_prime: Labeled paired-view embeddings with shape `[B_l, D]`.
        labels_labeled: Class labels with shape `[B_l]`.
        temperature_c: Temperature `tau_c`.
    """
    _validate_embedding_pair(
        z_labeled,
        z_labeled_prime,
        first_name="z_labeled",
        second_name="z_labeled_prime",
    )
    _validate_positive_temperature("temperature_c", temperature_c)

    batch_size = z_labeled.shape[0]
    if labels_labeled.ndim != 1:
        raise ValueError(
            "labels_labeled must have shape [B_l], "
            f"got {tuple(labels_labeled.shape)}."
        )
    if labels_labeled.shape[0] != batch_size:
        raise ValueError(
            "labels_labeled length must match embeddings batch size, got "
            f"{labels_labeled.shape[0]} vs {batch_size}."
        )
    if labels_labeled.dtype not in _INTEGER_DTYPES:
        raise TypeError(
            "labels_labeled must have an integer dtype, got "
            f"{labels_labeled.dtype}."
        )

    logits = (z_labeled @ z_labeled_prime.transpose(0, 1)) / temperature_c
    anchor_losses: list[Tensor] = []

    for anchor_index in range(batch_size):
        same_label_mask = labels_labeled == labels_labeled[anchor_index]
        positive_mask = same_label_mask.clone()
        positive_mask[anchor_index] = False

        positive_indices = torch.nonzero(positive_mask, as_tuple=False).squeeze(1)
        if positive_indices.numel() == 0:
            continue

        anchor_logits = logits[anchor_index]
        denominator_mask = torch.ones(batch_size, dtype=torch.bool, device=z_labeled.device)
        denominator_mask[anchor_index] = False
        log_denominator = torch.logsumexp(anchor_logits[denominator_mask], dim=0)

        positive_logits = anchor_logits[positive_indices]
        per_positive_losses = -positive_logits + log_denominator
        anchor_losses.append(per_positive_losses.mean())

    if len(anchor_losses) == 0:
        return torch.zeros((), device=z_labeled.device, dtype=z_labeled.dtype)

    return torch.stack(anchor_losses).mean()


if __name__ == "__main__":
    torch.manual_seed(0)

    batch_size = 6
    embedding_dim = 8

    z_demo = torch.nn.functional.normalize(
        torch.randn(batch_size, embedding_dim), dim=1
    )
    z_demo_prime = torch.nn.functional.normalize(
        torch.randn(batch_size, embedding_dim), dim=1
    )
    labels_demo = torch.tensor([0, 0, 1, 1, 2, 3], dtype=torch.long)

    loss_u = unsupervised_representation_loss(
        z=z_demo, z_prime=z_demo_prime, temperature_u=0.07
    )
    loss_s = supervised_representation_loss(
        z_labeled=z_demo,
        z_labeled_prime=z_demo_prime,
        labels_labeled=labels_demo,
        temperature_c=1.0,
    )

    print("z shape:", tuple(z_demo.shape))
    print("z_prime shape:", tuple(z_demo_prime.shape))
    print("unsupervised loss:", float(loss_u.item()))
    print("supervised loss:", float(loss_s.item()))
