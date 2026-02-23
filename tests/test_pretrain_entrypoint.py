import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import pretrain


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
        self._is_labeled = torch.tensor([True, False, True, False], dtype=torch.bool)

    def __len__(self) -> int:
        return int(self._targets.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | bool]:
        target = int(self._targets[index].item())
        is_labeled = bool(self._is_labeled[index].item())
        return {
            "view_a": torch.randn(1, 28, 28),
            "view_b": torch.randn(1, 28, 28),
            "target": target,
            "observed_label": target if is_labeled else -1,
            "is_labeled": is_labeled,
            "is_known_class": True,
            "index": index,
        }

    def get_split_stats(self) -> dict[str, object]:
        return {
            "num_samples": 4,
            "known_classes": [0, 1],
            "num_known_samples": 4,
            "num_labeled_samples": 2,
            "num_unlabeled_samples": 2,
            "per_class": {},
        }


class PretrainEntrypointTests(unittest.TestCase):
    def _make_args(
        self,
        pretrain_checkpoint_path: str,
        pretrain_metrics_path: str,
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
            shuffle=False,
            hidden_dim=16,
            projection_dim=8,
            num_prototypes=10,
            temperature_u=0.07,
            optimizer_name="sgd",
            learning_rate=0.01,
            weight_decay=0.0,
            momentum=0.0,
            seed=13,
            num_epochs=1,
            device="cpu",
            rotation_degrees=15.0,
            translate_x_fraction=0.1,
            translate_y_fraction=0.1,
            scale_min=0.9,
            scale_max=1.1,
            shear_degrees=8.0,
            blur_probability=0.2,
            blur_kernel_size=3,
            blur_sigma_min=0.1,
            blur_sigma_max=1.0,
            normalize_mean=0.1307,
            normalize_std=0.3081,
            pretrain_checkpoint_path=pretrain_checkpoint_path,
            pretrain_metrics_path=pretrain_metrics_path,
        )

    def test_run_from_args_smoke(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "pretrain.pt")
            metrics_path = str(Path(tmp_dir) / "pretrain_metrics.json")
            args = self._make_args(
                pretrain_checkpoint_path=checkpoint_path,
                pretrain_metrics_path=metrics_path,
            )
            with patch.object(pretrain, "MnistGcdDataset", _FakeMnistGcdDataset):
                exit_code = pretrain.run_from_args(args)

            self.assertEqual(exit_code, 0)
            self.assertTrue(Path(checkpoint_path).exists())
            self.assertTrue(Path(metrics_path).exists())
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            self.assertIn("backbone_state_dict", checkpoint)
            self.assertIn("projector_state_dict", checkpoint)


if __name__ == "__main__":
    unittest.main()
