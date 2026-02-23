"""Schedule resolvers for epoch-dependent SimGCD hyperparameters.

This module is intentionally explicit: each resolver maps
``(epoch_index, num_epochs, config) -> scalar`` so schedule behavior is easy
to inspect and reason about.
"""

from __future__ import annotations

import math

from simgcd.training_config import SimGcdScheduleConfig


def _validate_epoch_inputs(epoch_index: int, num_epochs: int) -> None:
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}.")
    if epoch_index < 0 or epoch_index >= num_epochs:
        raise ValueError(
            "epoch_index must satisfy 0 <= epoch_index < num_epochs, got "
            f"epoch_index={epoch_index}, num_epochs={num_epochs}."
        )


def _cosine_interpolate(start: float, end: float, progress: float) -> float:
    """Cosine interpolation from start to end with progress in [0, 1]."""
    if progress < 0.0 or progress > 1.0:
        raise ValueError(f"progress must be in [0, 1], got {progress}.")
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))


def resolve_teacher_temperature(
    epoch_index: int,
    num_epochs: int,
    schedule_config: SimGcdScheduleConfig,
) -> float:
    """Resolve teacher temperature τ_t for SimGCD self-distillation.

    In Sec. 4.2 and Sec. 5.1, τ_t controls target sharpness for the detached
    teacher distribution used in Eq. (4)'s unsupervised classification term.

    Modes:
    - ``linear_warmup``: matches the reference implementation's
      ``np.linspace(start, end, warmup_epochs)`` schedule.
    - ``cosine_warmup``: optional alternative retained for ablation studies.
    """
    _validate_epoch_inputs(epoch_index=epoch_index, num_epochs=num_epochs)

    mode = schedule_config.teacher_temperature_mode.strip().lower()
    if mode not in {"linear_warmup", "cosine_warmup"}:
        raise ValueError(
            "Unsupported teacher_temperature_mode, expected one of "
            "{'linear_warmup', 'cosine_warmup'}, "
            f"got {schedule_config.teacher_temperature_mode!r}."
        )

    start = schedule_config.teacher_temperature_start
    end = schedule_config.teacher_temperature_end
    warmup_epochs = schedule_config.teacher_temperature_warmup_epochs
    if warmup_epochs == 1:
        return end
    if epoch_index >= warmup_epochs:
        return end

    progress = float(epoch_index) / float(warmup_epochs - 1)
    if mode == "linear_warmup":
        return start + (end - start) * progress

    return _cosine_interpolate(start=start, end=end, progress=progress)


def resolve_learning_rate(
    epoch_index: int,
    num_epochs: int,
    schedule_config: SimGcdScheduleConfig,
    base_learning_rate: float,
) -> float:
    """Resolve training learning rate for one epoch.

    This pipeline stage intentionally keeps LR constant even though the paper
    reports cosine LR decay; that deviation is explicit and configurable via
    ``lr_schedule_mode``.
    """
    _validate_epoch_inputs(epoch_index=epoch_index, num_epochs=num_epochs)
    if base_learning_rate <= 0.0:
        raise ValueError(f"base_learning_rate must be positive, got {base_learning_rate}.")

    mode = schedule_config.lr_schedule_mode.strip().lower()
    if mode == "constant":
        return base_learning_rate

    raise ValueError(
        "Unsupported lr_schedule_mode for this stage, expected 'constant', "
        f"got {schedule_config.lr_schedule_mode!r}."
    )


if __name__ == "__main__":
    config = SimGcdScheduleConfig(
        teacher_temperature_mode="linear_warmup",
        teacher_temperature_start=0.07,
        teacher_temperature_end=0.04,
        teacher_temperature_warmup_epochs=5,
        lr_schedule_mode="constant",
    )
    for epoch in range(8):
        tau_t = resolve_teacher_temperature(
            epoch_index=epoch,
            num_epochs=8,
            schedule_config=config,
        )
        lr = resolve_learning_rate(
            epoch_index=epoch,
            num_epochs=8,
            schedule_config=config,
            base_learning_rate=0.1,
        )
        print(f"epoch={epoch} tau_t={tau_t:.6f} lr={lr:.6f}")
