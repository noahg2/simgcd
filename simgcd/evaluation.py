"""Evaluation utilities for SimGCD MNIST category discovery.

This module follows the SimGCD paper's evaluation protocol for clustering
accuracy (ACC): compute an optimal permutation between predicted cluster IDs
and ground-truth labels, then measure assignment accuracy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import Tensor
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tqdm.auto import tqdm

from simgcd.mnist_embedding_cnn import SimGcdMnistModel


@dataclass(frozen=True)
class EvalBatchOutputs:
    """Collected model outputs needed for metric computation.

    Shapes:
    - targets: [N], integer class IDs.
    - pred_labels: [N], integer predicted IDs from prototype argmax.
    - is_known_class: [N], bool mask for old/known classes.
    - hidden_features: [N, D], backbone features h=f(x) for representation plots.
    """

    targets: Tensor
    pred_labels: Tensor
    is_known_class: Tensor
    hidden_features: Tensor


@dataclass(frozen=True)
class SplitMetrics:
    """Scalar metrics for one subset (all/old/new)."""

    num_samples: int
    acc: float
    nmi: float
    ari: float


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation report with split-wise metrics."""

    num_samples_total: int
    num_old_samples: int
    num_new_samples: int
    all_metrics: SplitMetrics
    old_metrics: SplitMetrics
    new_metrics: SplitMetrics
    global_assignment: dict[int, int]
    known_classes: list[int]


def _require_tensor(batch: Mapping[str, Tensor | int | bool], key: str) -> Tensor:
    value = batch.get(key)
    if value is None:
        raise KeyError(f"batch is missing required key: {key!r}.")
    if isinstance(value, Tensor):
        return value
    return torch.as_tensor(value)


def _validate_vector(name: str, value: Tensor, batch_size: int) -> None:
    if value.ndim != 1:
        raise ValueError(f"{name} must have shape [B], got {tuple(value.shape)}.")
    if value.shape[0] != batch_size:
        raise ValueError(
            f"{name} must have batch size {batch_size}, got {value.shape[0]}."
        )


def collect_eval_outputs(
    model: SimGcdMnistModel,
    loader: Iterable[Mapping[str, Tensor | int | bool]],
    device: str,
    show_progress: bool,
) -> EvalBatchOutputs:
    """Collect predictions and metadata for full-dataset evaluation."""
    model.to(device)
    model.eval()

    targets_parts: list[Tensor] = []
    pred_parts: list[Tensor] = []
    known_parts: list[Tensor] = []
    hidden_parts: list[Tensor] = []

    loader_total: int | None = None
    try:
        loader_total = len(loader)  # type: ignore[arg-type]
    except TypeError:
        loader_total = None

    iterator = loader
    if show_progress:
        iterator = tqdm(loader, desc="eval batches", unit="batch", total=loader_total, leave=False)

    with torch.no_grad():
        for batch in iterator:
            view_a = _require_tensor(batch, "view_a").to(device=device)
            target = _require_tensor(batch, "target").to(dtype=torch.long)
            is_known_class = _require_tensor(batch, "is_known_class").to(dtype=torch.bool)

            if view_a.ndim != 4:
                raise ValueError(
                    f"view_a must have shape [B, C, H, W], got {tuple(view_a.shape)}."
                )

            batch_size = view_a.shape[0]
            _validate_vector(name="target", value=target, batch_size=batch_size)
            _validate_vector(
                name="is_known_class",
                value=is_known_class,
                batch_size=batch_size,
            )

            hidden_features = model.forward_backbone(view_a)
            if hidden_features.ndim != 2:
                raise ValueError(
                    "backbone output must have shape [B, D], "
                    f"got {tuple(hidden_features.shape)}."
                )
            if hidden_features.shape[0] != batch_size:
                raise ValueError(
                    "backbone output batch size must match inputs, got "
                    f"{hidden_features.shape[0]} vs {batch_size}."
                )
            logits = model.forward_prototypes(hidden_features)
            pred_labels = torch.argmax(logits, dim=1).to(dtype=torch.long)

            targets_parts.append(target.detach().cpu())
            pred_parts.append(pred_labels.detach().cpu())
            known_parts.append(is_known_class.detach().cpu())
            hidden_parts.append(hidden_features.detach().cpu())

    if len(targets_parts) == 0:
        raise ValueError("evaluation loader produced zero batches.")

    targets = torch.cat(targets_parts, dim=0)
    pred_labels = torch.cat(pred_parts, dim=0)
    is_known_class = torch.cat(known_parts, dim=0)
    hidden_features = torch.cat(hidden_parts, dim=0)
    return EvalBatchOutputs(
        targets=targets,
        pred_labels=pred_labels,
        is_known_class=is_known_class,
        hidden_features=hidden_features,
    )


def _build_global_assignment(y_true: np.ndarray, y_pred: np.ndarray) -> dict[int, int]:
    pred_labels = np.unique(y_pred)
    true_labels = np.unique(y_true)
    if pred_labels.size == 0:
        raise ValueError("predicted labels are empty.")
    if true_labels.size == 0:
        raise ValueError("ground-truth labels are empty.")

    pred_to_row = {int(label): idx for idx, label in enumerate(pred_labels)}
    true_to_col = {int(label): idx for idx, label in enumerate(true_labels)}
    contingency = np.zeros((pred_labels.size, true_labels.size), dtype=np.int64)

    for predicted, target in zip(y_pred.tolist(), y_true.tolist(), strict=True):
        contingency[pred_to_row[int(predicted)], true_to_col[int(target)]] += 1

    row_ind, col_ind = linear_sum_assignment(-contingency)
    assignment: dict[int, int] = {}
    for row_index, col_index in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        assignment[int(pred_labels[row_index])] = int(true_labels[col_index])
    for label in pred_labels.tolist():
        assignment.setdefault(int(label), -1)
    return assignment


def _compute_acc_with_assignment(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    assignment: Mapping[int, int],
) -> float:
    if y_true.size == 0:
        raise ValueError("cannot compute ACC on empty labels.")
    mapped_pred = np.array(
        [assignment.get(int(label), -1) for label in y_pred.tolist()],
        dtype=np.int64,
    )
    return float((mapped_pred == y_true).sum() / y_true.size)


def _compute_split_metrics(
    split_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    assignment: Mapping[int, int],
) -> SplitMetrics:
    subset_count = int(mask.sum())
    if subset_count <= 0:
        raise ValueError(f"{split_name} subset has zero samples.")

    y_true_subset = y_true[mask]
    y_pred_subset = y_pred[mask]
    return SplitMetrics(
        num_samples=subset_count,
        acc=_compute_acc_with_assignment(
            y_true=y_true_subset,
            y_pred=y_pred_subset,
            assignment=assignment,
        ),
        nmi=float(normalized_mutual_info_score(y_true_subset, y_pred_subset)),
        ari=float(adjusted_rand_score(y_true_subset, y_pred_subset)),
    )


def compute_evaluation_report(
    targets: Tensor,
    pred_labels: Tensor,
    is_known_class: Tensor,
    known_classes: list[int],
) -> EvaluationReport:
    """Compute all/old/new metrics from collected predictions."""
    if len(known_classes) == 0:
        raise ValueError("known_classes must not be empty.")
    if targets.ndim != 1:
        raise ValueError(f"targets must have shape [N], got {tuple(targets.shape)}.")
    if pred_labels.ndim != 1:
        raise ValueError(
            f"pred_labels must have shape [N], got {tuple(pred_labels.shape)}."
        )
    if is_known_class.ndim != 1:
        raise ValueError(
            "is_known_class must have shape [N], "
            f"got {tuple(is_known_class.shape)}."
        )
    if not (
        targets.shape[0] == pred_labels.shape[0] == is_known_class.shape[0]
    ):
        raise ValueError(
            "targets, pred_labels, and is_known_class must have the same length."
        )
    if targets.numel() == 0:
        raise ValueError("evaluation inputs are empty.")

    y_true = targets.to(dtype=torch.long).cpu().numpy()
    y_pred = pred_labels.to(dtype=torch.long).cpu().numpy()
    known_mask = is_known_class.to(dtype=torch.bool).cpu().numpy()
    global_assignment = _build_global_assignment(y_true=y_true, y_pred=y_pred)

    all_mask = np.ones_like(known_mask, dtype=np.bool_)
    old_mask = known_mask
    new_mask = ~known_mask

    all_metrics = _compute_split_metrics(
        split_name="all",
        y_true=y_true,
        y_pred=y_pred,
        mask=all_mask,
        assignment=global_assignment,
    )
    old_metrics = _compute_split_metrics(
        split_name="old",
        y_true=y_true,
        y_pred=y_pred,
        mask=old_mask,
        assignment=global_assignment,
    )
    new_metrics = _compute_split_metrics(
        split_name="new",
        y_true=y_true,
        y_pred=y_pred,
        mask=new_mask,
        assignment=global_assignment,
    )

    return EvaluationReport(
        num_samples_total=int(y_true.shape[0]),
        num_old_samples=int(old_mask.sum()),
        num_new_samples=int(new_mask.sum()),
        all_metrics=all_metrics,
        old_metrics=old_metrics,
        new_metrics=new_metrics,
        global_assignment=global_assignment,
        known_classes=sorted(known_classes),
    )


def evaluate_model(
    model: SimGcdMnistModel,
    loader: Iterable[Mapping[str, Tensor | int | bool]],
    device: str,
    known_classes: list[int],
    show_progress: bool = False,
) -> EvaluationReport:
    """Run full evaluation from dataloader to split-wise report."""
    outputs = collect_eval_outputs(
        model=model,
        loader=loader,
        device=device,
        show_progress=show_progress,
    )
    return compute_evaluation_report(
        targets=outputs.targets,
        pred_labels=outputs.pred_labels,
        is_known_class=outputs.is_known_class,
        known_classes=known_classes,
    )


def save_tsne_projection_figure(
    hidden_features: Tensor,
    pred_labels: Tensor,
    targets: Tensor,
    is_known_class: Tensor,
    known_classes: list[int],
    output_path: str,
    perplexity: float,
    learning_rate: float,
    max_iter: int,
    random_state: int,
    max_samples: int | None,
) -> None:
    """Save t-SNE visualizations of backbone features.

    Following the paper's representation-visualization style (Fig. 14), we use
    a 2D t-SNE projection of backbone features h=f(x). The output figure includes
    two plots: one colored by learned model labels (prototype argmax) and one
    colored by ground-truth class. Marker shape indicates old/new membership.
    """
    if hidden_features.ndim != 2:
        raise ValueError(
            "hidden_features must have shape [N, D], "
            f"got {tuple(hidden_features.shape)}."
        )
    num_samples = hidden_features.shape[0]
    if num_samples <= 0:
        raise ValueError("hidden_features must contain at least one sample.")
    if targets.ndim != 1:
        raise ValueError(f"targets must have shape [N], got {tuple(targets.shape)}.")
    if pred_labels.ndim != 1:
        raise ValueError(
            f"pred_labels must have shape [N], got {tuple(pred_labels.shape)}."
        )
    if is_known_class.ndim != 1:
        raise ValueError(
            "is_known_class must have shape [N], "
            f"got {tuple(is_known_class.shape)}."
        )
    if not (
        targets.shape[0] == pred_labels.shape[0] == is_known_class.shape[0] == num_samples
    ):
        raise ValueError(
            "hidden_features, pred_labels, targets, and is_known_class must have the same "
            "sample count."
        )
    if perplexity <= 0.0:
        raise ValueError(f"perplexity must be positive, got {perplexity}.")
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter}.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive when provided, got {max_samples}.")
    if len(known_classes) == 0:
        raise ValueError("known_classes must not be empty.")

    features_np = hidden_features.to(dtype=torch.float32).cpu().numpy()
    pred_labels_np = pred_labels.to(dtype=torch.long).cpu().numpy()
    targets_np = targets.to(dtype=torch.long).cpu().numpy()
    known_mask_np = is_known_class.to(dtype=torch.bool).cpu().numpy()

    if max_samples is not None and max_samples < num_samples:
        rng = np.random.default_rng(seed=random_state)
        selected_indices = rng.choice(num_samples, size=max_samples, replace=False)
        features_np = features_np[selected_indices]
        pred_labels_np = pred_labels_np[selected_indices]
        targets_np = targets_np[selected_indices]
        known_mask_np = known_mask_np[selected_indices]

    effective_num_samples = int(features_np.shape[0])
    if perplexity >= float(effective_num_samples):
        raise ValueError(
            "perplexity must be < num_samples "
            f"({effective_num_samples}) after t-SNE subsampling, got {perplexity}."
        )

    # Subsampling is only for representation visualization speed; quantitative
    # evaluation metrics are computed from the full evaluation split upstream.

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate=learning_rate,
        max_iter=max_iter,
        init="pca",
        random_state=random_state,
    )
    coordinates = tsne.fit_transform(features_np)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(nrows=1, ncols=2, figsize=(16.0, 7.0))
    label_views = [
        ("Learned labels (prototype argmax)", pred_labels_np),
        ("True labels", targets_np),
    ]
    for axis, (subplot_title, labels_np) in zip(axes, label_views, strict=True):
        unique_labels = sorted(np.unique(labels_np).tolist())
        color_map = plt.colormaps["tab10"]
        label_to_color = {
            int(label_id): color_map(index % 10)
            for index, label_id in enumerate(unique_labels)
        }

        for label_id in unique_labels:
            label_mask = labels_np == label_id
            label_color = label_to_color[int(label_id)]

            old_mask = label_mask & known_mask_np
            if int(old_mask.sum()) > 0:
                axis.scatter(
                    coordinates[old_mask, 0],
                    coordinates[old_mask, 1],
                    s=12.0,
                    marker="o",
                    c=[label_color],
                    alpha=0.8,
                    linewidths=0.2,
                    edgecolors="black",
                    label=f"label {label_id} (old)",
                )

            new_mask = label_mask & (~known_mask_np)
            if int(new_mask.sum()) > 0:
                axis.scatter(
                    coordinates[new_mask, 0],
                    coordinates[new_mask, 1],
                    s=12.0,
                    marker="x",
                    c=[label_color],
                    alpha=0.8,
                    linewidths=0.7,
                    label=f"label {label_id} (new)",
                )

        axis.set_title(subplot_title)
        axis.set_xlabel("t-SNE dim 1")
        axis.set_ylabel("t-SNE dim 2")
        axis.grid(True, linewidth=0.3, alpha=0.3)
        axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)

    figure.suptitle("SimGCD MNIST t-SNE of Backbone Features", fontsize=14)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def evaluation_report_to_dict(report: EvaluationReport) -> dict[str, object]:
    """Serialize report dataclass tree into JSON-compatible dict."""
    return asdict(report)


if __name__ == "__main__":
    # Minimal sanity check on synthetic labels.
    targets_demo = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    preds_demo = torch.tensor([2, 2, 0, 0, 1, 1], dtype=torch.long)
    known_demo = torch.tensor([True, True, True, True, False, False], dtype=torch.bool)
    demo = compute_evaluation_report(
        targets=targets_demo,
        pred_labels=preds_demo,
        is_known_class=known_demo,
        known_classes=[0, 1],
    )
    print(evaluation_report_to_dict(demo))
