"""Classification losses from SimGCD section 4.2.

Section 4.1 and section 4.2 intentionally operate on different features:
- Representation learning uses projection features z = g(f(x)).
- Classification uses hidden features h = f(x) and prototypes C.

This module implements section 4.2 objectives with explicit h/C inputs.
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


def _validate_feature_pair(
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
    if first.shape[1] <= 0:
        raise ValueError(
            f"{first_name} and {second_name} must have positive feature dimension, "
            f"got {tuple(first.shape)}."
        )


def _validate_prototypes(prototypes: Tensor, feature_dim: int) -> None:
    if prototypes.ndim != 2:
        raise ValueError(
            f"prototypes must have shape [K, D], got {tuple(prototypes.shape)}."
        )
    if prototypes.shape[1] != feature_dim:
        raise ValueError(
            "prototypes feature dimension must match hidden feature dimension, got "
            f"{prototypes.shape[1]} vs {feature_dim}."
        )
    if prototypes.shape[0] < 2:
        raise ValueError(
            f"prototypes must contain at least 2 classes, got K={prototypes.shape[0]}."
        )


def _validate_positive_temperature(name: str, temperature: float) -> None:
    if temperature <= 0.0:
        raise ValueError(f"{name} must be positive, got {temperature}.")


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value}.")


def _validate_labels(labels_labeled: Tensor, batch_size: int, num_classes: int) -> None:
    if labels_labeled.ndim != 1:
        raise ValueError(
            "labels_labeled must have shape [B_l], "
            f"got {tuple(labels_labeled.shape)}."
        )
    if labels_labeled.shape[0] != batch_size:
        raise ValueError(
            "labels_labeled length must match labeled batch size, got "
            f"{labels_labeled.shape[0]} vs {batch_size}."
        )
    if labels_labeled.dtype not in _INTEGER_DTYPES:
        raise TypeError(
            "labels_labeled must have an integer dtype, got "
            f"{labels_labeled.dtype}."
        )
    if labels_labeled.numel() == 0:
        return
    min_label = int(labels_labeled.min().item())
    max_label = int(labels_labeled.max().item())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            "labels_labeled values must be in [0, K-1], got range "
            f"[{min_label}, {max_label}] with K={num_classes}."
        )


def _prototype_cosine_logits(hidden_features: Tensor, prototypes: Tensor) -> Tensor:
    """Return cosine-similarity logits between h=f(x) and prototypes C."""
    hidden_features_norm = nnf.normalize(hidden_features, dim=1)
    prototypes_norm = nnf.normalize(prototypes, dim=1)
    return hidden_features_norm @ prototypes_norm.transpose(0, 1)


def _prototype_probabilities_from_features(
    hidden_features: Tensor,
    prototypes: Tensor,
    temperature: float,
) -> Tensor:
    """Eq. (3): softmax over prototype cosine logits scaled by 1 / temperature."""
    _validate_positive_temperature("temperature", temperature)
    logits = _prototype_cosine_logits(hidden_features=hidden_features, prototypes=prototypes)
    return nnf.softmax(logits / temperature, dim=1)


def supervised_classification_loss(
    hidden_features_view_a_labeled: Tensor,
    hidden_features_view_b_labeled: Tensor,
    prototypes: Tensor,
    labels_labeled: Tensor,
    temperature_s: float,
) -> Tensor:
    """Compute SimGCD section 4.2 supervised classification objective L^s_cls.

    Section 4.2 defines class probabilities from hidden features h=f(x) and
    prototypes C (Eq. 3). The supervised classification term then applies
    cross-entropy with ground-truth labels on labeled samples.
    """
    _validate_feature_pair(
        hidden_features_view_a_labeled,
        hidden_features_view_b_labeled,
        first_name="hidden_features_view_a_labeled",
        second_name="hidden_features_view_b_labeled",
    )
    _validate_positive_temperature("temperature_s", temperature_s)
    _validate_prototypes(prototypes=prototypes, feature_dim=hidden_features_view_a_labeled.shape[1])

    labeled_batch_size = hidden_features_view_a_labeled.shape[0]
    if labeled_batch_size == 0:
        return torch.zeros(
            (),
            device=hidden_features_view_a_labeled.device,
            dtype=hidden_features_view_a_labeled.dtype,
        )
    _validate_labels(
        labels_labeled=labels_labeled,
        batch_size=labeled_batch_size,
        num_classes=prototypes.shape[0],
    )

    logits_view_a = _prototype_cosine_logits(
        hidden_features=hidden_features_view_a_labeled,
        prototypes=prototypes,
    )
    logits_view_b = _prototype_cosine_logits(
        hidden_features=hidden_features_view_b_labeled,
        prototypes=prototypes,
    )
    log_probs_view_a = nnf.log_softmax(logits_view_a / temperature_s, dim=1)
    log_probs_view_b = nnf.log_softmax(logits_view_b / temperature_s, dim=1)

    negative_log_likelihood_a = -log_probs_view_a.gather(1, labels_labeled.unsqueeze(1)).squeeze(1)
    negative_log_likelihood_b = -log_probs_view_b.gather(1, labels_labeled.unsqueeze(1)).squeeze(1)
    return 0.5 * (negative_log_likelihood_a.mean() + negative_log_likelihood_b.mean())


def unsupervised_classification_loss(
    hidden_features_view_a: Tensor,
    hidden_features_view_b: Tensor,
    prototypes: Tensor,
    temperature_s: float,
    temperature_t: float,
    entropy_weight: float,
) -> Tensor:
    """Compute SimGCD section 4.2 unsupervised objective L^u_cls.

    L^u_cls combines:
    - symmetric cross-view self-distillation CE between teacher q' and student p
    - me-max regularizer on the batch-mean class distribution.

    This implementation is aligned with the reference training code
    (`ref/train.py` + `ref/model.py::DistillLoss`) for the two-view case:
    - teacher targets are detached sharpened softmaxes with temperature tau_t
    - student predictions use temperature tau_s
    - me-max term is `-H(p_bar) + log(K)` weighted by `entropy_weight`
      where K is the number of prototypes/classes.
    """
    _validate_feature_pair(
        hidden_features_view_a,
        hidden_features_view_b,
        first_name="hidden_features_view_a",
        second_name="hidden_features_view_b",
    )
    _validate_positive_temperature("temperature_s", temperature_s)
    _validate_positive_temperature("temperature_t", temperature_t)
    _validate_non_negative("entropy_weight", entropy_weight)
    _validate_prototypes(prototypes=prototypes, feature_dim=hidden_features_view_a.shape[1])

    batch_size = hidden_features_view_a.shape[0]
    if batch_size == 0:
        raise ValueError("unsupervised_classification_loss requires batch size > 0.")

    logits_view_a = _prototype_cosine_logits(
        hidden_features=hidden_features_view_a,
        prototypes=prototypes,
    )
    logits_view_b = _prototype_cosine_logits(
        hidden_features=hidden_features_view_b,
        prototypes=prototypes,
    )

    log_probs_student_a = nnf.log_softmax(logits_view_a / temperature_s, dim=1)
    log_probs_student_b = nnf.log_softmax(logits_view_b / temperature_s, dim=1)
    probs_student_a = log_probs_student_a.exp()
    probs_student_b = log_probs_student_b.exp()

    # Self-distillation teacher targets are sharpened predictions from the
    # opposite view and are detached from gradient updates.
    probs_teacher_a = _prototype_probabilities_from_features(
        hidden_features=hidden_features_view_a,
        prototypes=prototypes,
        temperature=temperature_t,
    ).detach()
    probs_teacher_b = _prototype_probabilities_from_features(
        hidden_features=hidden_features_view_b,
        prototypes=prototypes,
        temperature=temperature_t,
    ).detach()

    ce_teacher_b_to_student_a = -(probs_teacher_b * log_probs_student_a).sum(dim=1).mean()
    ce_teacher_a_to_student_b = -(probs_teacher_a * log_probs_student_b).sum(dim=1).mean()
    distillation_loss = 0.5 * (ce_teacher_b_to_student_a + ce_teacher_a_to_student_b)

    # Reference parity: me-max is written in ref as:
    #   -sum(log(p_bar ** (-p_bar))) + log(K)
    # which is algebraically equivalent to:
    #   -H(p_bar) + log(K)
    # We use the entropy form directly for clarity and numerical stability.
    mean_prediction = 0.5 * (probs_student_a.mean(dim=0) + probs_student_b.mean(dim=0))
    entropy = -(mean_prediction * torch.log(mean_prediction.clamp_min(1e-12))).sum()
    num_classes = int(prototypes.shape[0])
    me_max_loss = -entropy + torch.log(
        torch.tensor(float(num_classes), device=entropy.device, dtype=entropy.dtype)
    )
    return distillation_loss + entropy_weight * me_max_loss


if __name__ == "__main__":
    torch.manual_seed(0)
    batch_size = 6
    feature_dim = 8
    num_classes = 5

    hidden_a = torch.randn(batch_size, feature_dim)
    hidden_b = torch.randn(batch_size, feature_dim)
    prototypes_demo = torch.randn(num_classes, feature_dim)
    labels_demo = torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long)

    loss_supervised = supervised_classification_loss(
        hidden_features_view_a_labeled=hidden_a,
        hidden_features_view_b_labeled=hidden_b,
        prototypes=prototypes_demo,
        labels_labeled=labels_demo,
        temperature_s=0.1,
    )
    loss_unsupervised = unsupervised_classification_loss(
        hidden_features_view_a=hidden_a,
        hidden_features_view_b=hidden_b,
        prototypes=prototypes_demo,
        temperature_s=0.1,
        temperature_t=0.07,
        entropy_weight=0.1,
    )

    print("hidden feature shape:", tuple(hidden_a.shape))
    print("prototype shape:", tuple(prototypes_demo.shape))
    print("supervised classification loss:", float(loss_supervised.item()))
    print("unsupervised classification loss:", float(loss_unsupervised.item()))
