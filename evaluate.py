"""CLI entrypoint for SimGCD checkpoint evaluation on MNIST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from simgcd.evaluation import (
    collect_eval_outputs,
    compute_evaluation_report,
    evaluation_report_to_dict,
    save_tsne_projection_figure,
)
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.mnist_gcd_dataset import LabelFractionSpec, MnistGcdDataset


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
            return float(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "labeled_fraction scalar must be parseable as float."
            ) from error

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
            parsed[int(class_text.strip())] = float(ratio_text.strip())
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "Failed to parse class:ratio in labeled_fraction map."
            ) from error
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
            "Evaluate a trained SimGCD MNIST checkpoint with ACC/NMI/ARI "
            "for all/old/new subsets."
        )
    )

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--known-classes", type=_parse_known_classes, required=True)
    parser.add_argument("--labeled-fraction", type=_parse_labeled_fraction, required=True)
    parser.add_argument("--dataset-seed", type=int, required=True)
    parser.add_argument("--train-split", type=_parse_bool, required=True)
    parser.add_argument("--download-dataset", type=_parse_bool, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--pin-memory", type=_parse_bool, required=True)

    parser.add_argument("--hidden-dim", type=int, required=True)
    parser.add_argument("--projection-dim", type=int, required=True)
    parser.add_argument("--num-prototypes", type=int, required=True)

    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=str, required=True)

    parser.add_argument("--normalize-mean", type=float, required=True)
    parser.add_argument("--normalize-std", type=float, required=True)

    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--eval-metrics-path", type=str, required=False)
    parser.add_argument("--tsne-plot-path", type=str, required=True)
    parser.add_argument("--tsne-perplexity", type=float, required=True)
    parser.add_argument("--tsne-learning-rate", type=float, required=True)
    parser.add_argument("--tsne-max-iter", type=int, required=True)
    parser.add_argument("--tsne-random-state", type=int, required=True)
    parser.add_argument("--tsne-max-samples", type=int, required=False)
    parser.add_argument("--show-progress", type=_parse_bool, required=False, default=True)
    return parser


def _load_checkpoint_model(
    checkpoint_path: str,
    hidden_dim: int,
    projection_dim: int,
    num_prototypes: int,
    device: str,
) -> SimGcdMnistModel:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint_path does not exist: {checkpoint_path}")

    model = SimGcdMnistModel(
        hidden_dim=hidden_dim,
        projection_dim=projection_dim,
        num_prototypes=num_prototypes,
    )
    loaded = torch.load(path, map_location=device)
    state_dict: dict[str, Tensor]
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(
        loaded["state_dict"], dict
    ):
        state_dict = loaded["state_dict"]
    elif isinstance(loaded, dict):
        state_dict = loaded
    else:
        raise TypeError(
            "checkpoint file must contain a state_dict mapping or {'state_dict': ...}."
        )
    model.load_state_dict(state_dict=state_dict, strict=True)
    return model


def _write_metrics(path_text: str | None, payload: dict[str, object]) -> None:
    if path_text is None:
        return
    target = Path(path_text)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_from_args(args: argparse.Namespace) -> int:
    _set_global_seed(args.seed)
    print(
        "[evaluate] start",
        {
            "device": args.device,
            "batch_size": args.batch_size,
            "train_split": args.train_split,
            "checkpoint_path": args.checkpoint_path,
            "show_progress": args.show_progress,
        },
        flush=True,
    )

    base_transform = v2.Compose([v2.ToImage(), v2.ToDtype(dtype=torch.float32, scale=True)])
    pair_transform = v2.Compose(
        [v2.Normalize(mean=[args.normalize_mean], std=[args.normalize_std])]
    )
    print("[evaluate] building dataset", flush=True)
    dataset = MnistGcdDataset(
        root=args.data_root,
        known_classes=args.known_classes,
        labeled_fraction=args.labeled_fraction,
        seed=args.dataset_seed,
        train=args.train_split,
        download=args.download_dataset,
        base_transform=base_transform,
        pair_transform=pair_transform,
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    print(
        "[evaluate] dataloader ready",
        {
            "num_samples": len(dataset),
            "num_batches": len(loader),
            "num_workers": args.num_workers,
        },
        flush=True,
    )

    print("[evaluate] loading checkpoint", flush=True)
    model = _load_checkpoint_model(
        checkpoint_path=args.checkpoint_path,
        hidden_dim=args.hidden_dim,
        projection_dim=args.projection_dim,
        num_prototypes=args.num_prototypes,
        device=args.device,
    )
    print("[evaluate] collecting model outputs", flush=True)
    outputs = collect_eval_outputs(
        model=model,
        loader=loader,
        device=args.device,
        show_progress=args.show_progress,
    )
    print("[evaluate] computing metrics", flush=True)
    report = compute_evaluation_report(
        targets=outputs.targets,
        pred_labels=outputs.pred_labels,
        is_known_class=outputs.is_known_class,
        known_classes=args.known_classes,
    )
    print("[evaluate] generating t-SNE plots", flush=True)
    save_tsne_projection_figure(
        hidden_features=outputs.hidden_features,
        pred_labels=outputs.pred_labels,
        targets=outputs.targets,
        is_known_class=outputs.is_known_class,
        known_classes=args.known_classes,
        output_path=args.tsne_plot_path,
        perplexity=args.tsne_perplexity,
        learning_rate=args.tsne_learning_rate,
        max_iter=args.tsne_max_iter,
        random_state=args.tsne_random_state,
        max_samples=args.tsne_max_samples,
    )

    print(
        "Evaluation split:",
        {
            "num_samples_total": report.num_samples_total,
            "num_old_samples": report.num_old_samples,
            "num_new_samples": report.num_new_samples,
            "known_classes": report.known_classes,
        },
    )
    print(
        "Metrics all:",
        {
            "acc": report.all_metrics.acc,
            "nmi": report.all_metrics.nmi,
            "ari": report.all_metrics.ari,
        },
    )
    print(
        "Metrics old:",
        {
            "acc": report.old_metrics.acc,
            "nmi": report.old_metrics.nmi,
            "ari": report.old_metrics.ari,
        },
    )
    print(
        "Metrics new:",
        {
            "acc": report.new_metrics.acc,
            "nmi": report.new_metrics.nmi,
            "ari": report.new_metrics.ari,
        },
    )
    print(
        "t-SNE plots:",
        {
            "path": args.tsne_plot_path,
            "contents": ["learned-label coloring", "true-label coloring"],
        },
    )

    print("[evaluate] writing metrics payload", {"path": args.eval_metrics_path}, flush=True)
    _write_metrics(path_text=args.eval_metrics_path, payload=evaluation_report_to_dict(report))
    print("[evaluate] done", flush=True)
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
