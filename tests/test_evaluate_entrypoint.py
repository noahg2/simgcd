import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import evaluate
from simgcd.mnist_embedding_cnn import SimGcdMnistModel


class _FakeMnistGcdDataset:
    def __init__(
        self,
        root: str,
        known_classes: list[int],
        labeled_fraction,
        seed: int,
        train: bool,
        download: bool,
        base_transform,
        pair_transform,
    ) -> None:
        del root, known_classes, labeled_fraction, seed, train, download, base_transform, pair_transform
        self._targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        self._is_known = torch.tensor([True, True, False, False], dtype=torch.bool)

    def __len__(self) -> int:
        return int(self._targets.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | bool]:
        target = int(self._targets[index].item())
        return {
            "view_a": torch.randn(1, 28, 28),
            "view_b": torch.randn(1, 28, 28),
            "target": target,
            "observed_label": target if bool(self._is_known[index].item()) else -1,
            "is_labeled": bool(self._is_known[index].item()),
            "is_known_class": bool(self._is_known[index].item()),
            "index": index,
        }


class EvaluateEntrypointTests(unittest.TestCase):
    def _make_args(
        self,
        checkpoint_path: str,
        eval_metrics_path: str,
        tsne_plot_path: str,
        tsne_max_samples: int | None = None,
    ) -> argparse.Namespace:
        return argparse.Namespace(
            data_root="./ignored",
            known_classes=[0, 1],
            labeled_fraction=0.5,
            dataset_seed=7,
            train_split=True,
            download_dataset=False,
            batch_size=2,
            num_workers=0,
            pin_memory=False,
            hidden_dim=16,
            projection_dim=8,
            num_prototypes=10,
            seed=13,
            device="cpu",
            normalize_mean=0.1307,
            normalize_std=0.3081,
            checkpoint_path=checkpoint_path,
            eval_metrics_path=eval_metrics_path,
            tsne_plot_path=tsne_plot_path,
            tsne_perplexity=2.0,
            tsne_learning_rate=50.0,
            tsne_max_iter=500,
            tsne_random_state=13,
            tsne_max_samples=tsne_max_samples,
            show_progress=True,
        )

    def test_run_from_args_smoke(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "model.pt")
            eval_metrics_path = str(Path(tmp_dir) / "eval_metrics.json")
            tsne_plot_path = str(Path(tmp_dir) / "eval_tsne.png")
            model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
            torch.save(model.state_dict(), checkpoint_path)

            args = self._make_args(
                checkpoint_path=checkpoint_path,
                eval_metrics_path=eval_metrics_path,
                tsne_plot_path=tsne_plot_path,
            )

            with patch.object(evaluate, "MnistGcdDataset", _FakeMnistGcdDataset):
                exit_code = evaluate.run_from_args(args)

            self.assertEqual(exit_code, 0)
            self.assertTrue(Path(eval_metrics_path).exists())
            self.assertTrue(Path(tsne_plot_path).exists())
            payload = json.loads(Path(eval_metrics_path).read_text(encoding="utf-8"))
            self.assertEqual(payload["num_samples_total"], 4)
            self.assertIn("all_metrics", payload)
            self.assertIn("old_metrics", payload)
            self.assertIn("new_metrics", payload)
            self.assertIn("global_assignment", payload)

    def test_run_from_args_smoke_with_tsne_subsample(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "model.pt")
            eval_metrics_path = str(Path(tmp_dir) / "eval_metrics.json")
            tsne_plot_path = str(Path(tmp_dir) / "eval_tsne.png")
            model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
            torch.save(model.state_dict(), checkpoint_path)

            args = self._make_args(
                checkpoint_path=checkpoint_path,
                eval_metrics_path=eval_metrics_path,
                tsne_plot_path=tsne_plot_path,
                tsne_max_samples=3,
            )

            with patch.object(evaluate, "MnistGcdDataset", _FakeMnistGcdDataset):
                exit_code = evaluate.run_from_args(args)

            self.assertEqual(exit_code, 0)
            self.assertTrue(Path(eval_metrics_path).exists())
            self.assertTrue(Path(tsne_plot_path).exists())


if __name__ == "__main__":
    unittest.main()
