"""Training loop utilities for SimGCD MNIST experiments.

The fit loop resolves epoch-wise scheduled hyperparameters explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping

import torch
from torch import Tensor
from torch.optim import Optimizer

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.schedules import resolve_learning_rate, resolve_teacher_temperature
from simgcd.train_step import compute_simgcd_losses
from simgcd.training_config import (
    SimGcdLossConfig,
    SimGcdOptimizerConfig,
    SimGcdScheduleConfig,
)


@dataclass(frozen=True)
class SimGcdEpochMetrics:
    """Averaged scalar metrics for one training epoch."""

    epoch_index: int
    num_batches: int
    num_samples: int
    num_labeled_samples: int
    loss_total: float
    loss_unsupervised_representation: float
    loss_supervised_representation: float
    loss_unsupervised_classification: float
    loss_supervised_classification: float
    loss_entropy: float
    learning_rate: float
    temperature_t: float


def build_optimizer(
    model: SimGcdMnistModel,
    optimizer_config: SimGcdOptimizerConfig,
) -> Optimizer:
    """Build optimizer from explicit config."""
    name = optimizer_config.optimizer_name.strip().lower()
    if name == "sgd":
        return torch.optim.SGD(
            params=model.parameters(),
            lr=optimizer_config.learning_rate,
            momentum=optimizer_config.momentum,
            weight_decay=optimizer_config.weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            params=model.parameters(),
            lr=optimizer_config.learning_rate,
            weight_decay=optimizer_config.weight_decay,
        )
    raise ValueError(
        "optimizer_name must be one of {'sgd', 'adamw'}, "
        f"got {optimizer_config.optimizer_name!r}."
    )


def _require_metric_denominator(num_samples: int) -> None:
    if num_samples <= 0:
        raise ValueError("training loader produced zero samples for this epoch.")


def _set_optimizer_learning_rate(optimizer: Optimizer, learning_rate: float) -> None:
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
    if len(optimizer.param_groups) == 0:
        raise ValueError("optimizer has no parameter groups.")
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate


def _read_optimizer_learning_rate(optimizer: Optimizer) -> float:
    if len(optimizer.param_groups) == 0:
        raise ValueError("optimizer has no parameter groups.")
    return float(optimizer.param_groups[0]["lr"])


def train_one_epoch(
    model: SimGcdMnistModel,
    loader: Iterable[Mapping[str, Tensor | int | bool]],
    optimizer: Optimizer,
    loss_config: SimGcdLossConfig,
    device: str,
    epoch_index: int,
) -> SimGcdEpochMetrics:
    """Run one optimization epoch on Eq. (1)-(4) objective.

    The optimized scalar is:
    - L_total = L_rep + L_cls
    where L_rep and L_cls follow section 4 balancing with lambda.
    """
    model.to(device)
    model.train()

    weighted_total = 0.0
    weighted_u_rep = 0.0
    weighted_s_rep = 0.0
    weighted_u_cls = 0.0
    weighted_s_cls = 0.0
    weighted_entropy = 0.0
    num_samples = 0
    num_labeled_samples = 0
    num_batches = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        breakdown = compute_simgcd_losses(
            model=model,
            batch=batch,
            loss_config=loss_config,
        )
        breakdown.loss_total.backward()
        optimizer.step()

        batch_size = breakdown.batch_size
        labeled_count = breakdown.labeled_count
        num_samples += batch_size
        num_labeled_samples += labeled_count
        num_batches += 1

        weighted_total += float(breakdown.loss_total.detach().item()) * batch_size
        weighted_u_rep += (
            float(breakdown.loss_unsupervised_representation.detach().item()) * batch_size
        )
        weighted_s_rep += (
            float(breakdown.loss_supervised_representation.detach().item()) * batch_size
        )
        weighted_u_cls += (
            float(breakdown.loss_unsupervised_classification.detach().item()) * batch_size
        )
        weighted_s_cls += (
            float(breakdown.loss_supervised_classification.detach().item()) * batch_size
        )
        weighted_entropy += float(breakdown.loss_entropy.detach().item()) * batch_size

    _require_metric_denominator(num_samples=num_samples)

    inv = 1.0 / float(num_samples)
    return SimGcdEpochMetrics(
        epoch_index=epoch_index,
        num_batches=num_batches,
        num_samples=num_samples,
        num_labeled_samples=num_labeled_samples,
        loss_total=weighted_total * inv,
        loss_unsupervised_representation=weighted_u_rep * inv,
        loss_supervised_representation=weighted_s_rep * inv,
        loss_unsupervised_classification=weighted_u_cls * inv,
        loss_supervised_classification=weighted_s_cls * inv,
        loss_entropy=weighted_entropy * inv,
        learning_rate=_read_optimizer_learning_rate(optimizer=optimizer),
        temperature_t=loss_config.temperature_t,
    )


def fit(
    model: SimGcdMnistModel,
    train_loader: Iterable[Mapping[str, Tensor | int | bool]],
    optimizer: Optimizer,
    loss_config: SimGcdLossConfig,
    schedule_config: SimGcdScheduleConfig,
    device: str,
    num_epochs: int,
    base_learning_rate: float,
) -> list[SimGcdEpochMetrics]:
    """Train for the configured number of epochs and return metrics history."""
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}.")
    if base_learning_rate <= 0.0:
        raise ValueError(f"base_learning_rate must be positive, got {base_learning_rate}.")

    print(f"[fit] start: epochs={num_epochs} device={device}", flush=True)
    history: list[SimGcdEpochMetrics] = []
    for epoch_index in range(num_epochs):
        epoch_learning_rate = resolve_learning_rate(
            epoch_index=epoch_index,
            num_epochs=num_epochs,
            schedule_config=schedule_config,
            base_learning_rate=base_learning_rate,
        )
        _set_optimizer_learning_rate(optimizer=optimizer, learning_rate=epoch_learning_rate)

        # Eq. (4) uses teacher distribution q sharpened by τ_t. We expose
        # epoch-wise τ_t explicitly to match the paper's warmup strategy.
        epoch_temperature_t = resolve_teacher_temperature(
            epoch_index=epoch_index,
            num_epochs=num_epochs,
            schedule_config=schedule_config,
        )
        epoch_loss_config = replace(loss_config, temperature_t=epoch_temperature_t)

        metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_config=epoch_loss_config,
            device=device,
            epoch_index=epoch_index,
        )
        history.append(metrics)
        print(
            "[fit] "
            f"epoch={metrics.epoch_index + 1}/{num_epochs} "
            f"total={metrics.loss_total:.6f} "
            f"u_rep_raw={metrics.loss_unsupervised_representation:.6f} "
            f"s_rep_raw={metrics.loss_supervised_representation:.6f} "
            f"u_cls_raw={metrics.loss_unsupervised_classification:.6f} "
            f"s_cls_raw={metrics.loss_supervised_classification:.6f} "
            f"entropy_raw={metrics.loss_entropy:.6f} "
            f"lr={metrics.learning_rate:.6f} "
            f"tau_t={metrics.temperature_t:.6f} "
            f"labeled={metrics.num_labeled_samples}/{metrics.num_samples} "
            f"batches={metrics.num_batches}",
            flush=True,
        )
    print("[fit] done", flush=True)
    return history


if __name__ == "__main__":
    from torch.utils.data import DataLoader, Dataset

    from simgcd.training_config import SimGcdOptimizerConfig, SimGcdScheduleConfig

    class _DemoDataset(Dataset[dict[str, Tensor]]):
        def __init__(self, size: int) -> None:
            self._size = size
            self._targets = torch.randint(0, 10, (size,), dtype=torch.long)
            self._is_labeled = torch.rand(size) < 0.5

        def __len__(self) -> int:
            return self._size

        def __getitem__(self, index: int) -> dict[str, Tensor]:
            observed = torch.tensor(-1, dtype=torch.long)
            if bool(self._is_labeled[index].item()):
                observed = self._targets[index]
            return {
                "view_a": torch.randn(1, 28, 28),
                "view_b": torch.randn(1, 28, 28),
                "observed_label": observed,
                "is_labeled": self._is_labeled[index],
            }

    torch.manual_seed(0)
    model_demo = SimGcdMnistModel(hidden_dim=64, projection_dim=32, num_prototypes=10)
    optimizer_demo = build_optimizer(
        model=model_demo,
        optimizer_config=SimGcdOptimizerConfig(
            optimizer_name="sgd",
            learning_rate=0.05,
            weight_decay=0.0,
            momentum=0.9,
        ),
    )
    loss_cfg_demo = SimGcdLossConfig(
        lambda_balance=0.35,
        temperature_u=1.0,
        temperature_c=0.07,
        temperature_s=0.1,
        temperature_t=0.07,
        entropy_weight=0.1,
    )
    schedule_cfg_demo = SimGcdScheduleConfig(
        teacher_temperature_mode="linear_warmup",
        teacher_temperature_start=0.07,
        teacher_temperature_end=0.04,
        teacher_temperature_warmup_epochs=2,
        lr_schedule_mode="constant",
    )
    demo_loader = DataLoader(_DemoDataset(size=32), batch_size=8, shuffle=True)
    demo_history = fit(
        model=model_demo,
        train_loader=demo_loader,
        optimizer=optimizer_demo,
        loss_config=loss_cfg_demo,
        schedule_config=schedule_cfg_demo,
        device="cpu",
        num_epochs=2,
        base_learning_rate=0.05,
    )
    for m in demo_history:
        print(
            f"epoch={m.epoch_index} total={m.loss_total:.4f} "
            f"u_rep_raw={m.loss_unsupervised_representation:.4f} "
            f"s_rep_raw={m.loss_supervised_representation:.4f} "
            f"u_cls_raw={m.loss_unsupervised_classification:.4f} "
            f"s_cls_raw={m.loss_supervised_classification:.4f} "
            f"entropy_raw={m.loss_entropy:.4f} lr={m.learning_rate:.4f} "
            f"tau_t={m.temperature_t:.4f} batches={m.num_batches}"
        )
