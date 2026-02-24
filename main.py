"""CLI entrypoint for running SimGCD MNIST training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from simgcd.mnist_augmentations import MnistAugmentationConfig, build_mnist_pair_transform
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.mnist_gcd_dataset import LabelFractionSpec, MnistGcdDataset
from simgcd.trainer import build_optimizer, fit
from simgcd.training_config import (
    SimGcdDataConfig,
    SimGcdExperimentConfig,
    SimGcdLossConfig,
    SimGcdModelConfig,
    SimGcdOptimizerConfig,
    SimGcdRuntimeConfig,
    SimGcdScheduleConfig,
)


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Expected a boolean value in {{true,false,1,0,yes,no}}, got {value!r}."
    )


def _parse_known_classes(value: str) -> list[int]:
    if value.strip() == "":
        raise argparse.ArgumentTypeError("known_classes must not be empty.")
    try:
        classes = [int(part.strip()) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"known_classes must be a comma-separated integer list, got {value!r}."
        ) from error
    if len(classes) == 0:
        raise argparse.ArgumentTypeError("known_classes must contain at least one class id.")
    return classes


def _parse_labeled_fraction(value: str) -> LabelFractionSpec:
    text = value.strip()
    if text == "":
        raise argparse.ArgumentTypeError("labeled_fraction must not be empty.")

    # Scalar mode: e.g. "0.5"
    if ":" not in text:
        try:
            scalar = float(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "labeled_fraction scalar must be parseable as float."
            ) from error
        return scalar

    # Per-class map mode: e.g. "0:0.5,1:0.3,2:0.1"
    parsed: dict[int, float] = {}
    chunks = [chunk.strip() for chunk in text.split(",") if chunk.strip() != ""]
    if len(chunks) == 0:
        raise argparse.ArgumentTypeError(
            "labeled_fraction map must contain at least one class:ratio pair."
        )
    for chunk in chunks:
        if ":" not in chunk:
            raise argparse.ArgumentTypeError(
                "labeled_fraction map entries must use class:ratio format."
            )
        class_text, ratio_text = chunk.split(":", maxsplit=1)
        try:
            class_id = int(class_text.strip())
            ratio = float(ratio_text.strip())
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "Failed to parse class:ratio in labeled_fraction map."
            ) from error
        parsed[class_id] = ratio
    return parsed


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train SimGCD MNIST with explicit hyperparameters "
            "(no hidden training defaults)."
        )
    )

    # Data + loading
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--known-classes", type=_parse_known_classes, required=True)
    parser.add_argument("--labeled-fraction", type=_parse_labeled_fraction, required=True)
    parser.add_argument("--dataset-seed", type=int, required=True)
    parser.add_argument("--train-split", type=_parse_bool, required=True)
    parser.add_argument("--download-dataset", type=_parse_bool, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--pin-memory", type=_parse_bool, required=True)
    parser.add_argument("--shuffle", type=_parse_bool, required=True)

    # Model
    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--projection-dim", type=int, required=True)
    parser.add_argument("--num-prototypes", type=int, required=True)

    # Loss
    parser.add_argument("--lambda-balance", type=float, required=True)
    parser.add_argument("--temperature-u", type=float, required=True)
    parser.add_argument("--temperature-c", type=float, required=True)
    parser.add_argument("--temperature-s", type=float, required=True)
    parser.add_argument("--temperature-t", type=float, required=True)
    parser.add_argument("--entropy-weight", type=float, required=True)

    # Optimizer
    parser.add_argument("--optimizer-name", type=str, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--momentum", type=float, required=True)

    # Schedules
    parser.add_argument("--teacher-temperature-mode", type=str, required=True)
    parser.add_argument("--teacher-temperature-start", type=float, required=True)
    parser.add_argument("--teacher-temperature-end", type=float, required=True)
    parser.add_argument("--teacher-temperature-warmup-epochs", type=int, required=True)
    parser.add_argument("--lr-schedule-mode", type=str, required=True)

    # Runtime
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-epochs", type=int, required=True)
    parser.add_argument("--device", type=str, required=True)

    # Augmentations
    parser.add_argument("--rotation-degrees", type=float, required=True)
    parser.add_argument("--translate-x-fraction", type=float, required=True)
    parser.add_argument("--translate-y-fraction", type=float, required=True)
    parser.add_argument("--scale-min", type=float, required=True)
    parser.add_argument("--scale-max", type=float, required=True)
    parser.add_argument("--shear-degrees", type=float, required=True)
    parser.add_argument("--blur-probability", type=float, required=True)
    parser.add_argument("--blur-kernel-size", type=int, required=True)
    parser.add_argument("--blur-sigma-min", type=float, required=True)
    parser.add_argument("--blur-sigma-max", type=float, required=True)
    parser.add_argument("--normalize-mean", type=float, required=True)
    parser.add_argument("--normalize-std", type=float, required=True)

    # Optional output artifacts
    parser.add_argument("--pretrained-backbone-path", type=str, required=False)
    parser.add_argument("--checkpoint-path", type=str, required=False)
    parser.add_argument("--metrics-path", type=str, required=False)
    return parser


def _build_configs(args: argparse.Namespace) -> tuple[SimGcdExperimentConfig, MnistAugmentationConfig]:
    experiment = SimGcdExperimentConfig(
        data=SimGcdDataConfig(
            root=args.data_root,
            known_classes=args.known_classes,
            labeled_fraction=args.labeled_fraction,
            seed=args.dataset_seed,
            train=args.train_split,
            download=args.download_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        ),
        model=SimGcdModelConfig(
            hidden_dim=args.hidden_dim,
            projection_dim=args.projection_dim,
            num_prototypes=args.num_prototypes,
        ),
        loss=SimGcdLossConfig(
            lambda_balance=args.lambda_balance,
            temperature_u=args.temperature_u,
            temperature_c=args.temperature_c,
            temperature_s=args.temperature_s,
            temperature_t=args.temperature_t,
            entropy_weight=args.entropy_weight,
        ),
        optimizer=SimGcdOptimizerConfig(
            optimizer_name=args.optimizer_name,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
        ),
        schedule=SimGcdScheduleConfig(
            teacher_temperature_mode=args.teacher_temperature_mode,
            teacher_temperature_start=args.teacher_temperature_start,
            teacher_temperature_end=args.teacher_temperature_end,
            teacher_temperature_warmup_epochs=args.teacher_temperature_warmup_epochs,
            lr_schedule_mode=args.lr_schedule_mode,
        ),
        runtime=SimGcdRuntimeConfig(
            seed=args.seed,
            num_epochs=args.num_epochs,
            device=args.device,
        ),
    )

    augmentation = MnistAugmentationConfig(
        rotation_degrees=args.rotation_degrees,
        translate_x_fraction=args.translate_x_fraction,
        translate_y_fraction=args.translate_y_fraction,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        shear_degrees=args.shear_degrees,
        blur_probability=args.blur_probability,
        blur_kernel_size=args.blur_kernel_size,
        blur_sigma_min=args.blur_sigma_min,
        blur_sigma_max=args.blur_sigma_max,
        normalize_mean=args.normalize_mean,
        normalize_std=args.normalize_std,
    )
    return experiment, augmentation


def _maybe_write_outputs(
    checkpoint_path: str | None,
    metrics_path: str | None,
    model: SimGcdMnistModel,
    history: list,
) -> None:
    if checkpoint_path is not None:
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), target)
    if metrics_path is not None:
        target = Path(metrics_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = [metric.__dict__ for metric in history]
        target.write_text(json.dumps(serialized, indent=2), encoding="utf-8")


def _maybe_load_pretrained_backbone(
    pretrained_backbone_path: str | None,
    model: SimGcdMnistModel,
    device: str,
) -> None:
    if pretrained_backbone_path is None:
        return
    path = Path(pretrained_backbone_path)
    if not path.exists():
        raise FileNotFoundError(
            f"pretrained_backbone_path does not exist: {pretrained_backbone_path}"
        )
    loaded = torch.load(path, map_location=device)
    if not isinstance(loaded, Mapping):
        raise TypeError(
            "pretrained_backbone_path must point to a checkpoint mapping with "
            "'backbone_state_dict'."
        )
    backbone_state_dict = loaded.get("backbone_state_dict")
    if not isinstance(backbone_state_dict, Mapping):
        raise TypeError(
            "pretrained_backbone_path checkpoint must include 'backbone_state_dict' "
            "as a mapping."
        )
    model.backbone_f.load_state_dict(state_dict=backbone_state_dict, strict=True)
    print(
        "[main] loaded pretrained backbone",
        {"path": pretrained_backbone_path},
        flush=True,
    )


def run_from_args(args: argparse.Namespace) -> int:
    experiment, augmentation = _build_configs(args)
    _set_global_seed(experiment.runtime.seed)

    pair_transform = build_mnist_pair_transform(config=augmentation)
    base_transform = v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = MnistGcdDataset(
        root=experiment.data.root,
        known_classes=experiment.data.known_classes,
        labeled_fraction=experiment.data.labeled_fraction,
        seed=experiment.data.seed,
        train=experiment.data.train,
        download=experiment.data.download,
        base_transform=base_transform,
        pair_transform=pair_transform,
    )
    split_stats = dataset.get_split_stats()
    print(
        "Dataset split:",
        {
            "num_samples": split_stats["num_samples"],
            "num_labeled_samples": split_stats["num_labeled_samples"],
            "num_unlabeled_samples": split_stats["num_unlabeled_samples"],
            "known_classes": split_stats["known_classes"],
        },
    )

    generator = torch.Generator()
    generator.manual_seed(experiment.runtime.seed)
    loader = DataLoader(
        dataset=dataset,
        batch_size=experiment.data.batch_size,
        shuffle=args.shuffle,
        num_workers=experiment.data.num_workers,
        pin_memory=experiment.data.pin_memory,
        generator=generator,
    )

    model = SimGcdMnistModel(
        hidden_dim=experiment.model.hidden_dim,
        projection_dim=experiment.model.projection_dim,
        num_prototypes=experiment.model.num_prototypes,
    )
    _maybe_load_pretrained_backbone(
        pretrained_backbone_path=args.pretrained_backbone_path,
        model=model,
        device=experiment.runtime.device,
    )
    optimizer = build_optimizer(model=model, optimizer_config=experiment.optimizer)
    history = fit(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        loss_config=experiment.loss,
        schedule_config=experiment.schedule,
        device=experiment.runtime.device,
        num_epochs=experiment.runtime.num_epochs,
        base_learning_rate=experiment.optimizer.learning_rate,
    )

    for metrics in history:
        print(
            f"epoch={metrics.epoch_index} total={metrics.loss_total:.6f} "
            f"u_rep_raw={metrics.loss_unsupervised_representation:.6f} "
            f"s_rep_raw={metrics.loss_supervised_representation:.6f} "
            f"u_cls_raw={metrics.loss_unsupervised_classification:.6f} "
            f"s_cls_raw={metrics.loss_supervised_classification:.6f} "
            f"entropy_raw={metrics.loss_entropy:.6f} "
            f"labeled_samples={metrics.num_labeled_samples}/{metrics.num_samples}"
        )

    _maybe_write_outputs(
        checkpoint_path=args.checkpoint_path,
        metrics_path=args.metrics_path,
        model=model,
        history=history,
    )
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
