"""Representation losses from SimGCD section 4.1.

This module implements the two representation objectives described in section
4.1 of the SimGCD paper:
- Unsupervised contrastive representation loss on all samples.
- Supervised contrastive representation loss on labeled samples.
"""

from __future__ import annotations

import torch
import torch.nn.functional as nnf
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

    This follows the reference implementation in `ref/model.py::info_nce_logits`
    (used in `ref/train.py`) for the two-view SimCLR-style InfoNCE term.
    In that implementation:
    - both views are concatenated into one `[2B, D]` feature tensor
    - each anchor has one positive (the other view of the same sample)
    - negatives are all other `2B-2` entries
    - a single CE loss is applied over logits `[positive, negatives...]`

    Assumption:
    - `z` and `z_prime` are projector outputs `g(f(x))`; this function applies
      L2 normalization internally to match `info_nce_logits`.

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
            "to construct positives/negatives over 2B views."
        )

    # Reference parity: concatenate both stochastic views exactly as the
    # published code does before building the similarity matrix.
    features = torch.cat([z, z_prime], dim=0)
    features = nnf.normalize(features, dim=1)
    two_b = features.shape[0]

    # Sample IDs identify positive pairs across views:
    # [0,1,...,B-1,0,1,...,B-1].
    sample_ids = torch.arange(batch_size, device=features.device)
    pair_ids = torch.cat([sample_ids, sample_ids], dim=0)
    positive_mask = pair_ids.unsqueeze(0) == pair_ids.unsqueeze(1)

    similarity_matrix = (features @ features.transpose(0, 1)) / temperature_u

    # Remove self-contrast positions (diagonal), matching:
    #   labels = labels[~mask].view(...)
    #   similarity_matrix = similarity_matrix[~mask].view(...)
    self_mask = torch.eye(two_b, dtype=torch.bool, device=features.device)
    positives_and_negatives = similarity_matrix[~self_mask].view(two_b, -1)
    positive_mask_wo_self = positive_mask[~self_mask].view(two_b, -1)

    # Organize logits as [positive, negatives...] so CE target is always 0.
    positives = positives_and_negatives[positive_mask_wo_self].view(two_b, -1)
    negatives = positives_and_negatives[~positive_mask_wo_self].view(two_b, -1)
    logits = torch.cat([positives, negatives], dim=1)
    target_index = torch.zeros(two_b, dtype=torch.long, device=features.device)
    return nnf.cross_entropy(logits, target_index)


def supervised_representation_loss(
    z_labeled: Tensor,
    z_labeled_prime: Tensor,
    labels_labeled: Tensor,
    temperature_c: float,
) -> Tensor:
    """Compute SimGCD section 4.1 supervised representation loss.

    This follows the reference `SupConLoss` implementation (`ref/model.py`)
    as used in `ref/train.py` with two views.

    Construction:
    - features are stacked as `[B_l, 2, D]`
    - anchors are all views (`contrast_mode='all'`)
    - positives are entries sharing the same class label (including the
      paired augmentation of the same sample)
    - self-contrast entries are removed with a diagonal logits mask
    - each anchor averages log-probabilities across its positive set

    Assumptions:
    - `z_labeled` and `z_labeled_prime` are projector outputs and already
      normalized (matching the reference training call site).
    - `labels_labeled` correspond exactly to rows of the labeled tensors.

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

    if batch_size == 0:
        return torch.zeros((), device=z_labeled.device, dtype=z_labeled.dtype)

    # Mirror the reference tensor layout: features[batch, view, dim].
    features = torch.stack([z_labeled, z_labeled_prime], dim=1)

    # Mask[i, j] = 1 iff sample i and sample j share class label.
    class_match_mask = (
        labels_labeled.contiguous().view(-1, 1)
        == labels_labeled.contiguous().view(1, -1)
    ).to(dtype=features.dtype)

    contrast_count = features.shape[1]  # two views
    contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)  # [2B_l, D]
    anchor_features = contrast_features
    anchor_count = contrast_count

    anchor_dot_contrast = (anchor_features @ contrast_features.transpose(0, 1)) / temperature_c

    # Numerical stabilization by subtracting per-row max, detached exactly as
    # in the reference implementation.
    logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
    logits = anchor_dot_contrast - logits_max.detach()

    # Expand class match mask across all anchors/views and remove self-contrast.
    expanded_mask = class_match_mask.repeat(anchor_count, contrast_count)
    logits_mask = torch.ones_like(expanded_mask)
    logits_mask = torch.scatter(
        logits_mask,
        1,
        torch.arange(batch_size * anchor_count, device=features.device).view(-1, 1),
        0,
    )
    expanded_mask = expanded_mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

    # For each anchor, average log-probability over its positive set.
    mean_log_prob_pos = (expanded_mask * log_prob).sum(1) / expanded_mask.sum(1)

    # In ref/SupConLoss defaults, base_temperature == temperature, so the
    # multiplicative ratio equals 1. We keep the equivalent simplified form.
    loss = -mean_log_prob_pos
    return loss.view(anchor_count, batch_size).mean()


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
        temperature_c=0.07,
    )

    print("z shape:", tuple(z_demo.shape))
    print("z_prime shape:", tuple(z_demo_prime.shape))
    print("unsupervised loss:", float(loss_u.item()))
    print("supervised loss:", float(loss_s.item()))
