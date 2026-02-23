"""Explicit configuration objects for SimGCD training routines.

The goal is to keep experiment choices traceable: all critical
pipeline/training hyperparameters are required fields.
"""

from __future__ import annotations

from dataclasses import dataclass

from simgcd.mnist_gcd_dataset import LabelFractionSpec


@dataclass(frozen=True)
class SimGcdDataConfig:
    """Dataset/data-loader configuration for MNIST SimGCD runs."""

    root: str
    known_classes: list[int]
    labeled_fraction: LabelFractionSpec
    seed: int
    train: bool
    download: bool
    batch_size: int
    num_workers: int
    pin_memory: bool

    def __post_init__(self) -> None:
        if self.root.strip() == "":
            raise ValueError("root must not be empty.")
        if len(self.known_classes) == 0:
            raise ValueError("known_classes must not be empty.")
        if self.batch_size <= 1:
            raise ValueError(
                "batch_size must be > 1 because two-view InfoNCE needs cross-sample negatives."
            )
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")


@dataclass(frozen=True)
class SimGcdModelConfig:
    """Model dimensions for f, g, and prototype set C."""

    hidden_dim: int
    projection_dim: int
    num_prototypes: int

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.projection_dim <= 0:
            raise ValueError("projection_dim must be positive.")
        if self.num_prototypes < 2:
            raise ValueError("num_prototypes must be >= 2.")


@dataclass(frozen=True)
class SimGcdLossConfig:
    """SimGCD objective weights and temperatures (Sec. 4, Eq. 1-4)."""

    lambda_balance: float
    temperature_u: float
    temperature_c: float
    temperature_s: float
    temperature_t: float
    entropy_weight: float

    def __post_init__(self) -> None:
        if self.lambda_balance < 0.0 or self.lambda_balance > 1.0:
            raise ValueError("lambda_balance must be in [0.0, 1.0].")
        if self.temperature_u <= 0.0:
            raise ValueError("temperature_u must be positive.")
        if self.temperature_c <= 0.0:
            raise ValueError("temperature_c must be positive.")
        if self.temperature_s <= 0.0:
            raise ValueError("temperature_s must be positive.")
        if self.temperature_t <= 0.0:
            raise ValueError("temperature_t must be positive.")
        if self.entropy_weight < 0.0:
            raise ValueError("entropy_weight must be non-negative.")


@dataclass(frozen=True)
class SimGcdOptimizerConfig:
    """Optimizer and schedule-ready scalar hyperparameters."""

    optimizer_name: str
    learning_rate: float
    weight_decay: float
    momentum: float

    def __post_init__(self) -> None:
        if self.optimizer_name.strip() == "":
            raise ValueError("optimizer_name must not be empty.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.momentum < 0.0:
            raise ValueError("momentum must be non-negative.")


@dataclass(frozen=True)
class SimGcdScheduleConfig:
    """Schedule controls for time-varying hyperparameters in training."""

    teacher_temperature_mode: str
    teacher_temperature_start: float
    teacher_temperature_end: float
    teacher_temperature_warmup_epochs: int
    lr_schedule_mode: str

    def __post_init__(self) -> None:
        teacher_mode = self.teacher_temperature_mode.strip().lower()
        if teacher_mode not in {"linear_warmup", "cosine_warmup"}:
            raise ValueError(
                "teacher_temperature_mode must be one of "
                "{'linear_warmup', 'cosine_warmup'}, "
                f"got {self.teacher_temperature_mode!r}."
            )
        if self.teacher_temperature_start <= 0.0:
            raise ValueError("teacher_temperature_start must be positive.")
        if self.teacher_temperature_end <= 0.0:
            raise ValueError("teacher_temperature_end must be positive.")
        if self.teacher_temperature_warmup_epochs <= 0:
            raise ValueError("teacher_temperature_warmup_epochs must be positive.")

        lr_mode = self.lr_schedule_mode.strip().lower()
        if lr_mode != "constant":
            raise ValueError(
                "lr_schedule_mode must be 'constant' for this pipeline stage, "
                f"got {self.lr_schedule_mode!r}."
            )


@dataclass(frozen=True)
class SimGcdRuntimeConfig:
    """Run-level controls that affect reproducibility and execution."""

    seed: int
    num_epochs: int
    device: str

    def __post_init__(self) -> None:
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")
        if self.device.strip() == "":
            raise ValueError("device must not be empty.")


@dataclass(frozen=True)
class SimGcdExperimentConfig:
    """Top-level experiment contract."""

    data: SimGcdDataConfig
    model: SimGcdModelConfig
    loss: SimGcdLossConfig
    optimizer: SimGcdOptimizerConfig
    schedule: SimGcdScheduleConfig
    runtime: SimGcdRuntimeConfig


@dataclass(frozen=True)
class SimGcdPretrainDataConfig:
    """Dataset/data-loader configuration for InfoNCE pretraining."""

    root: str
    known_classes: list[int]
    labeled_fraction: LabelFractionSpec
    seed: int
    train: bool
    download: bool
    batch_size: int
    num_workers: int
    pin_memory: bool
    shuffle: bool

    def __post_init__(self) -> None:
        if self.root.strip() == "":
            raise ValueError("root must not be empty.")
        if len(self.known_classes) == 0:
            raise ValueError("known_classes must not be empty.")
        if self.batch_size <= 1:
            raise ValueError(
                "batch_size must be > 1 because two-view InfoNCE needs cross-sample negatives."
            )
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")


@dataclass(frozen=True)
class SimGcdPretrainModelConfig:
    """Model dimensions for InfoNCE pretraining."""

    hidden_dim: int
    projection_dim: int
    num_prototypes: int

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.projection_dim <= 0:
            raise ValueError("projection_dim must be positive.")
        if self.num_prototypes < 2:
            raise ValueError("num_prototypes must be >= 2.")


@dataclass(frozen=True)
class SimGcdPretrainLossConfig:
    """InfoNCE temperature for section 4.1 representation pretraining."""

    temperature_u: float

    def __post_init__(self) -> None:
        if self.temperature_u <= 0.0:
            raise ValueError("temperature_u must be positive.")


@dataclass(frozen=True)
class SimGcdPretrainOptimizerConfig:
    """Optimizer configuration for InfoNCE pretraining."""

    optimizer_name: str
    learning_rate: float
    weight_decay: float
    momentum: float

    def __post_init__(self) -> None:
        if self.optimizer_name.strip() == "":
            raise ValueError("optimizer_name must not be empty.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.momentum < 0.0:
            raise ValueError("momentum must be non-negative.")


@dataclass(frozen=True)
class SimGcdPretrainRuntimeConfig:
    """Run-level controls for InfoNCE pretraining."""

    seed: int
    num_epochs: int
    device: str

    def __post_init__(self) -> None:
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")
        if self.device.strip() == "":
            raise ValueError("device must not be empty.")


@dataclass(frozen=True)
class SimGcdPretrainExperimentConfig:
    """Top-level pretraining experiment contract."""

    data: SimGcdPretrainDataConfig
    model: SimGcdPretrainModelConfig
    loss: SimGcdPretrainLossConfig
    optimizer: SimGcdPretrainOptimizerConfig
    runtime: SimGcdPretrainRuntimeConfig


if __name__ == "__main__":
    demo = SimGcdExperimentConfig(
        data=SimGcdDataConfig(
            root="./data",
            known_classes=[0, 1, 2, 3, 4],
            labeled_fraction=0.5,
            seed=7,
            train=True,
            download=False,
            batch_size=128,
            num_workers=4,
            pin_memory=True,
        ),
        model=SimGcdModelConfig(hidden_dim=128, projection_dim=64, num_prototypes=10),
        loss=SimGcdLossConfig(
            lambda_balance=0.35,
            temperature_u=1.0,
            temperature_c=0.07,
            temperature_s=0.1,
            temperature_t=0.07,
            entropy_weight=0.1,
        ),
        optimizer=SimGcdOptimizerConfig(
            optimizer_name="sgd",
            learning_rate=0.1,
            weight_decay=1e-4,
            momentum=0.9,
        ),
        schedule=SimGcdScheduleConfig(
            teacher_temperature_mode="linear_warmup",
            teacher_temperature_start=0.07,
            teacher_temperature_end=0.04,
            teacher_temperature_warmup_epochs=30,
            lr_schedule_mode="constant",
        ),
        runtime=SimGcdRuntimeConfig(seed=7, num_epochs=200, device="cpu"),
    )
    print(demo)
