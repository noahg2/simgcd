"""CLI entrypoint for InfoNCE pretraining of SimGCD backbone/projector."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from simgcd.mnist_augmentations import MnistAugmentationConfig, build_mnist_pair_transform
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.mnist_gcd_dataset import LabelFractionSpec, MnistGcdDataset
from simgcd.pretrainer import build_pretrain_optimizer, fit_pretrain
from simgcd.training_config import (
    SimGcdPretrainDataConfig,
    SimGcdPretrainExperimentConfig,
    SimGcdPretrainLossConfig,
    SimGcdPretrainModelConfig,
    SimGcdPretrainOptimizerConfig,
    SimGcdPretrainRuntimeConfig,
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

    if ":" not in text:
        try:
            scalar = float(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "labeled_fraction scalar must be parseable as float."
            ) from error
        return scalar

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
            "Pretrain SimGCD backbone/projector with two-view InfoNCE before "
            "main SimGCD objective training."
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

    # InfoNCE loss
    parser.add_argument("--temperature-u", type=float, required=True)

    # Optimizer
    parser.add_argument("--optimizer-name", type=str, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--momentum", type=float, required=True)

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
    parser.add_argument("--pretrain-checkpoint-path", type=str, required=False)
    parser.add_argument("--pretrain-metrics-path", type=str, required=False)
    return parser


def _build_configs(
    args: argparse.Namespace,
) -> tuple[SimGcdPretrainExperimentConfig, MnistAugmentationConfig]:
    experiment = SimGcdPretrainExperimentConfig(
        data=SimGcdPretrainDataConfig(
            root=args.data_root,
            known_classes=args.known_classes,
            labeled_fraction=args.labeled_fraction,
            seed=args.dataset_seed,
            train=args.train_split,
            download=args.download_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            shuffle=args.shuffle,
        ),
        model=SimGcdPretrainModelConfig(
            hidden_dim=args.hidden_dim,
            projection_dim=args.projection_dim,
            num_prototypes=args.num_prototypes,
        ),
        loss=SimGcdPretrainLossConfig(
            temperature_u=args.temperature_u,
        ),
        optimizer=SimGcdPretrainOptimizerConfig(
            optimizer_name=args.optimizer_name,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
        ),
        runtime=SimGcdPretrainRuntimeConfig(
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
    pretrain_checkpoint_path: str | None,
    pretrain_metrics_path: str | None,
    model: SimGcdMnistModel,
    history: list,
    experiment: SimGcdPretrainExperimentConfig,
    augmentation: MnistAugmentationConfig,
) -> None:
    if pretrain_checkpoint_path is not None:
        target = Path(pretrain_checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_payload = {
            "backbone_state_dict": model.backbone_f.state_dict(),
            "projector_state_dict": model.projector_g.state_dict(),
            "pretrain_experiment_config": asdict(experiment),
            "pretrain_augmentation_config": asdict(augmentation),
        }
        torch.save(checkpoint_payload, target)
    if pretrain_metrics_path is not None:
        target = Path(pretrain_metrics_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = [metric.__dict__ for metric in history]
        target.write_text(json.dumps(serialized, indent=2), encoding="utf-8")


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
        "Pretrain dataset split:",
        {
            "num_samples": split_stats["num_samples"],
            "num_labeled_samples": split_stats["num_labeled_samples"],
            "num_unlabeled_samples": split_stats["num_unlabeled_samples"],
            "known_classes": split_stats["known_classes"],
            "shuffle": experiment.data.shuffle,
        },
    )

    generator = torch.Generator()
    generator.manual_seed(experiment.runtime.seed)
    loader = DataLoader(
        dataset=dataset,
        batch_size=experiment.data.batch_size,
        shuffle=experiment.data.shuffle,
        num_workers=experiment.data.num_workers,
        pin_memory=experiment.data.pin_memory,
        generator=generator,
    )

    model = SimGcdMnistModel(
        hidden_dim=experiment.model.hidden_dim,
        projection_dim=experiment.model.projection_dim,
        num_prototypes=experiment.model.num_prototypes,
    )
    optimizer = build_pretrain_optimizer(
        model=model,
        optimizer_config=experiment.optimizer,
    )
    history = fit_pretrain(
        model=model,
        train_loader=loader,
        optimizer=optimizer,
        loss_config=experiment.loss,
        device=experiment.runtime.device,
        num_epochs=experiment.runtime.num_epochs,
        base_learning_rate=experiment.optimizer.learning_rate,
    )
    for metrics in history:
        print(
            f"pretrain_epoch={metrics.epoch_index} "
            f"loss_u_rep={metrics.loss_representation:.6f} "
            f"samples={metrics.num_samples}",
        )

    _maybe_write_outputs(
        pretrain_checkpoint_path=args.pretrain_checkpoint_path,
        pretrain_metrics_path=args.pretrain_metrics_path,
        model=model,
        history=history,
        experiment=experiment,
        augmentation=augmentation,
    )
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
