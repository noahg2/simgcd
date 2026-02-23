"""Training loop utilities for SimGCD InfoNCE pretraining."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from torch import Tensor
from torch.optim import Optimizer
import torch

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.pretrain_step import compute_pretrain_loss
from simgcd.training_config import (
    SimGcdPretrainLossConfig,
    SimGcdPretrainOptimizerConfig,
)


@dataclass(frozen=True)
class SimGcdPretrainEpochMetrics:
    """Averaged scalar metrics for one pretraining epoch."""

    epoch_index: int
    num_batches: int
    num_samples: int
    loss_representation: float
    learning_rate: float
    temperature_u: float


def _representation_parameters(model: SimGcdMnistModel) -> list[Tensor]:
    params = list(model.backbone_f.parameters()) + list(model.projector_g.parameters())
    if len(params) == 0:
        raise ValueError("backbone/projector parameter set is empty.")
    return params


def build_pretrain_optimizer(
    model: SimGcdMnistModel,
    optimizer_config: SimGcdPretrainOptimizerConfig,
) -> Optimizer:
    """Build optimizer for only f and g parameters during InfoNCE pretraining."""
    name = optimizer_config.optimizer_name.strip().lower()
    params = _representation_parameters(model=model)
    if name == "sgd":
        return torch.optim.SGD(
            params=params,
            lr=optimizer_config.learning_rate,
            momentum=optimizer_config.momentum,
            weight_decay=optimizer_config.weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            params=params,
            lr=optimizer_config.learning_rate,
            weight_decay=optimizer_config.weight_decay,
        )
    raise ValueError(
        "optimizer_name must be one of {'sgd', 'adamw'}, "
        f"got {optimizer_config.optimizer_name!r}."
    )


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


def _require_metric_denominator(num_samples: int) -> None:
    if num_samples <= 0:
        raise ValueError("pretraining loader produced zero samples for this epoch.")


def train_one_pretrain_epoch(
    model: SimGcdMnistModel,
    loader: Iterable[Mapping[str, Tensor | int | bool]],
    optimizer: Optimizer,
    loss_config: SimGcdPretrainLossConfig,
    device: str,
    epoch_index: int,
) -> SimGcdPretrainEpochMetrics:
    """Run one optimization epoch on section-4.1 unsupervised representation loss."""
    model.to(device)
    model.train()

    weighted_loss = 0.0
    num_samples = 0
    num_batches = 0

    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        breakdown = compute_pretrain_loss(
            model=model,
            batch=batch,
            loss_config=loss_config,
        )
        breakdown.loss_representation.backward()
        optimizer.step()

        batch_size = breakdown.batch_size
        num_samples += batch_size
        num_batches += 1
        weighted_loss += float(breakdown.loss_representation.detach().item()) * batch_size

    _require_metric_denominator(num_samples=num_samples)
    avg_loss = weighted_loss / float(num_samples)
    return SimGcdPretrainEpochMetrics(
        epoch_index=epoch_index,
        num_batches=num_batches,
        num_samples=num_samples,
        loss_representation=avg_loss,
        learning_rate=_read_optimizer_learning_rate(optimizer=optimizer),
        temperature_u=loss_config.temperature_u,
    )


def fit_pretrain(
    model: SimGcdMnistModel,
    train_loader: Iterable[Mapping[str, Tensor | int | bool]],
    optimizer: Optimizer,
    loss_config: SimGcdPretrainLossConfig,
    device: str,
    num_epochs: int,
    base_learning_rate: float,
) -> list[SimGcdPretrainEpochMetrics]:
    """Train for the configured number of pretraining epochs."""
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}.")
    if base_learning_rate <= 0.0:
        raise ValueError(f"base_learning_rate must be positive, got {base_learning_rate}.")

    print(f"[pretrain] start: epochs={num_epochs} device={device}", flush=True)
    _set_optimizer_learning_rate(optimizer=optimizer, learning_rate=base_learning_rate)

    history: list[SimGcdPretrainEpochMetrics] = []
    for epoch_index in range(num_epochs):
        metrics = train_one_pretrain_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_config=loss_config,
            device=device,
            epoch_index=epoch_index,
        )
        history.append(metrics)
        print(
            "[pretrain] "
            f"epoch={metrics.epoch_index + 1}/{num_epochs} "
            f"loss_u_rep={metrics.loss_representation:.6f} "
            f"lr={metrics.learning_rate:.6f} "
            f"tau_u={metrics.temperature_u:.6f} "
            f"samples={metrics.num_samples} "
            f"batches={metrics.num_batches}",
            flush=True,
        )
    print("[pretrain] done", flush=True)
    return history


if __name__ == "__main__":
    from torch.utils.data import DataLoader, Dataset

    class _DemoDataset(Dataset[dict[str, Tensor]]):
        def __init__(self, size: int) -> None:
            self._size = size

        def __len__(self) -> int:
            return self._size

        def __getitem__(self, index: int) -> dict[str, Tensor]:
            del index
            return {
                "view_a": torch.randn(1, 28, 28),
                "view_b": torch.randn(1, 28, 28),
            }

    torch.manual_seed(0)
    model_demo = SimGcdMnistModel(hidden_dim=64, projection_dim=32, num_prototypes=10)
    optimizer_demo = build_pretrain_optimizer(
        model=model_demo,
        optimizer_config=SimGcdPretrainOptimizerConfig(
            optimizer_name="sgd",
            learning_rate=0.05,
            weight_decay=0.0,
            momentum=0.9,
        ),
    )
    loss_cfg_demo = SimGcdPretrainLossConfig(temperature_u=0.07)
    loader_demo = DataLoader(_DemoDataset(size=32), batch_size=8, shuffle=False)
    history_demo = fit_pretrain(
        model=model_demo,
        train_loader=loader_demo,
        optimizer=optimizer_demo,
        loss_config=loss_cfg_demo,
        device="cpu",
        num_epochs=2,
        base_learning_rate=0.05,
    )
    print("history length:", len(history_demo))
