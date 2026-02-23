"""Debug classification-head argmax distributions for a SimGCD model.

This script initializes a model (optionally loading a checkpoint) and reports
how often each prototype index is the most likely predicted label on MNIST
training samples.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping as MappingCollection
from pathlib import Path
import random
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from tqdm.auto import tqdm

from simgcd.mnist_augmentations import MnistAugmentationConfig, build_mnist_pair_transform
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.mnist_gcd_dataset import LabelFractionSpec, MnistGcdDataset


@dataclass(frozen=True)
class PredictionDistributionReport:
    """Argmax label histogram for one input mode."""

    mode: str
    num_samples: int
    num_prototypes: int
    argmax_counts: dict[int, int]
    argmax_fractions: dict[int, float]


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


def _require_device_available(device: str) -> None:
    normalized = device.strip().lower()
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            "CUDA device requested, but torch.cuda.is_available() is False. "
            f"Requested device: {device!r}."
        )


def _require_tensor(batch: Mapping[str, Tensor | int | bool], key: str) -> Tensor:
    value = batch.get(key)
    if value is None:
        raise KeyError(f"batch is missing required key: {key!r}.")
    if isinstance(value, Tensor):
        return value
    return torch.as_tensor(value)


def _build_loader(
    *,
    data_root: str,
    known_classes: list[int],
    labeled_fraction: LabelFractionSpec,
    dataset_seed: int,
    train_split: bool,
    download_dataset: bool,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    pair_transform,
) -> DataLoader:
    base_transform = v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)])
    dataset = MnistGcdDataset(
        root=data_root,
        known_classes=known_classes,
        labeled_fraction=labeled_fraction,
        seed=dataset_seed,
        train=train_split,
        download=download_dataset,
        base_transform=base_transform,
        pair_transform=pair_transform,
    )
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _maybe_load_pretrained_model(
    pretrained_model_path: str | None,
    model: SimGcdMnistModel,
    device: str,
) -> None:
    if pretrained_model_path is None:
        return

    path = Path(pretrained_model_path)
    if not path.exists():
        raise FileNotFoundError(f"pretrained_model_path does not exist: {pretrained_model_path}")

    loaded = torch.load(path, map_location=device)

    if not isinstance(loaded, MappingCollection):
        raise TypeError(
            "pretrained_model_path must contain a mapping checkpoint payload."
        )

    loaded_any = dict(loaded)
    if "backbone_state_dict" in loaded_any:
        backbone_state = loaded_any["backbone_state_dict"]
        if not isinstance(backbone_state, MappingCollection):
            raise TypeError(
                "Checkpoint field 'backbone_state_dict' must be a mapping."
            )
        model.backbone_f.load_state_dict(backbone_state, strict=True)
        if "projector_state_dict" in loaded_any:
            projector_state = loaded_any["projector_state_dict"]
            if not isinstance(projector_state, MappingCollection):
                raise TypeError(
                    "Checkpoint field 'projector_state_dict' must be a mapping."
                )
            model.projector_g.load_state_dict(projector_state, strict=True)
        print(
            "[debug-initial-predictions] loaded pretrain checkpoint",
            {
                "path": pretrained_model_path,
                "loaded_backbone": True,
                "loaded_projector": "projector_state_dict" in loaded_any,
            },
        )
        return

    if "state_dict" in loaded_any:
        state_dict = loaded_any["state_dict"]
        if not isinstance(state_dict, MappingCollection):
            raise TypeError("Checkpoint field 'state_dict' must be a mapping.")
        model.load_state_dict(state_dict, strict=True)
        print(
            "[debug-initial-predictions] loaded model state_dict checkpoint",
            {"path": pretrained_model_path},
        )
        return

    # Fallback: treat payload itself as a model state_dict mapping.
    model.load_state_dict(loaded_any, strict=True)
    print(
        "[debug-initial-predictions] loaded raw model state_dict",
        {"path": pretrained_model_path},
    )


def collect_argmax_distribution(
    *,
    model: SimGcdMnistModel,
    loader: Iterable[Mapping[str, Tensor | int | bool]],
    device: str,
    mode: str,
    max_samples: int | None,
    show_progress: bool,
) -> PredictionDistributionReport:
    """Compute argmax histogram over prototype logits for one data pipeline.

    Classification-path consistency with SimGCD Eq. (3)/(4):
    - h = f(x) via backbone.
    - logits over prototypes C via cosine classifier.
    - predicted label is argmax over prototype logits.
    """
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive when provided, got {max_samples}.")

    model.to(device)
    model.eval()

    counts = torch.zeros(model.num_prototypes, dtype=torch.long)
    num_seen = 0

    loader_total: int | None = None
    try:
        loader_total = len(loader)  # type: ignore[arg-type]
    except TypeError:
        loader_total = None

    iterator = loader
    if show_progress:
        iterator = tqdm(
            loader,
            desc=f"{mode} batches",
            unit="batch",
            total=loader_total,
            leave=False,
        )

    with torch.no_grad():
        for batch in iterator:
            if max_samples is not None and num_seen >= max_samples:
                break

            view_a = _require_tensor(batch, "view_a")
            if view_a.ndim != 4:
                raise ValueError(
                    "view_a must have shape [B, C, H, W], "
                    f"got {tuple(view_a.shape)}."
                )

            if max_samples is not None:
                remaining = max_samples - num_seen
                if remaining <= 0:
                    break
                if view_a.shape[0] > remaining:
                    view_a = view_a[:remaining]

            view_a = view_a.to(device=device)
            hidden_features = model.forward_backbone(view_a)
            logits = model.forward_prototypes(hidden_features)
            pred_labels = torch.argmax(logits, dim=1).to(dtype=torch.long).detach().cpu()

            batch_counts = torch.bincount(pred_labels, minlength=model.num_prototypes)
            if batch_counts.shape[0] != model.num_prototypes:
                batch_counts = batch_counts[: model.num_prototypes]
            counts += batch_counts
            num_seen += int(pred_labels.numel())

    if num_seen == 0:
        raise ValueError(
            "No samples were processed. Check dataloader contents and max_samples."
        )

    argmax_counts = {
        prototype_id: int(counts[prototype_id].item())
        for prototype_id in range(model.num_prototypes)
    }
    argmax_fractions = {
        prototype_id: argmax_counts[prototype_id] / float(num_seen)
        for prototype_id in range(model.num_prototypes)
    }
    return PredictionDistributionReport(
        mode=mode,
        num_samples=num_seen,
        num_prototypes=model.num_prototypes,
        argmax_counts=argmax_counts,
        argmax_fractions=argmax_fractions,
    )


def _print_report(report: PredictionDistributionReport) -> None:
    print(
        f"[debug-initial-predictions] mode={report.mode}",
        {
            "num_samples": report.num_samples,
            "num_prototypes": report.num_prototypes,
            "argmax_counts": report.argmax_counts,
            "argmax_fractions": report.argmax_fractions,
        },
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run MNIST samples through a SimGCD model (optionally pretrained) and "
            "print argmax-label distributions from the classification head."
        )
    )

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--known-classes", type=_parse_known_classes, required=True)
    parser.add_argument("--labeled-fraction", type=_parse_labeled_fraction, required=True)
    parser.add_argument("--dataset-seed", type=int, required=True)
    parser.add_argument("--train-split", type=_parse_bool, required=False, default=True)
    parser.add_argument("--download-dataset", type=_parse_bool, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--pin-memory", type=_parse_bool, required=True)
    parser.add_argument("--max-samples", type=int, required=False)
    parser.add_argument("--show-progress", type=_parse_bool, required=False, default=True)

    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--projection-dim", type=int, required=True)
    parser.add_argument("--num-prototypes", type=int, required=True)
    parser.add_argument("--pretrained-model-path", type=str, required=False)

    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=str, required=True)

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
    return parser


def run_from_args(args: argparse.Namespace) -> int:
    _require_device_available(args.device)
    _set_global_seed(args.seed)

    model = SimGcdMnistModel(
        hidden_dim=args.hidden_dim,
        projection_dim=args.projection_dim,
        num_prototypes=args.num_prototypes,
    )
    _maybe_load_pretrained_model(
        pretrained_model_path=args.pretrained_model_path,
        model=model,
        device=args.device,
    )

    deterministic_pair_transform = v2.Compose(
        [v2.Normalize(mean=[args.normalize_mean], std=[args.normalize_std])]
    )
    deterministic_loader = _build_loader(
        data_root=args.data_root,
        known_classes=args.known_classes,
        labeled_fraction=args.labeled_fraction,
        dataset_seed=args.dataset_seed,
        train_split=args.train_split,
        download_dataset=args.download_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        pair_transform=deterministic_pair_transform,
    )
    deterministic_report = collect_argmax_distribution(
        model=model,
        loader=deterministic_loader,
        device=args.device,
        mode="deterministic",
        max_samples=args.max_samples,
        show_progress=args.show_progress,
    )
    _print_report(deterministic_report)

    augmentation_config = MnistAugmentationConfig(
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
    augmented_pair_transform = build_mnist_pair_transform(config=augmentation_config)
    augmented_loader = _build_loader(
        data_root=args.data_root,
        known_classes=args.known_classes,
        labeled_fraction=args.labeled_fraction,
        dataset_seed=args.dataset_seed,
        train_split=args.train_split,
        download_dataset=args.download_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        pair_transform=augmented_pair_transform,
    )
    augmented_report = collect_argmax_distribution(
        model=model,
        loader=augmented_loader,
        device=args.device,
        mode="augmented",
        max_samples=args.max_samples,
        show_progress=args.show_progress,
    )
    _print_report(augmented_report)
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
