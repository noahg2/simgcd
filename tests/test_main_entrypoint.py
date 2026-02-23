import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import main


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
        observed_label = target if is_labeled else -1
        return {
            "view_a": torch.randn(1, 28, 28),
            "view_b": torch.randn(1, 28, 28),
            "target": target,
            "observed_label": observed_label,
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


class MainEntrypointTests(unittest.TestCase):
    def _make_args(
        self,
        checkpoint_path: str,
        metrics_path: str,
        pretrained_backbone_path: str | None = None,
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
            lambda_balance=0.35,
            temperature_u=0.07,
            temperature_c=1.0,
            temperature_s=0.1,
            temperature_t=0.07,
            entropy_weight=0.1,
            optimizer_name="sgd",
            learning_rate=0.01,
            weight_decay=0.0,
            momentum=0.0,
            teacher_temperature_mode="linear_warmup",
            teacher_temperature_start=0.07,
            teacher_temperature_end=0.04,
            teacher_temperature_warmup_epochs=30,
            lr_schedule_mode="constant",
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
            pretrained_backbone_path=pretrained_backbone_path,
            checkpoint_path=checkpoint_path,
            metrics_path=metrics_path,
        )

    def test_run_from_args_smoke(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "model.pt")
            metrics_path = str(Path(tmp_dir) / "metrics.json")
            args = self._make_args(
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
            )

            with patch.object(main, "MnistGcdDataset", _FakeMnistGcdDataset):
                exit_code = main.run_from_args(args)

            self.assertEqual(exit_code, 0)
            self.assertTrue(Path(checkpoint_path).exists())
            self.assertTrue(Path(metrics_path).exists())
            metrics_text = Path(metrics_path).read_text(encoding="utf-8")
            self.assertIn('"epoch_index": 0', metrics_text)

    def test_run_from_args_smoke_with_pretrained_backbone(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "model.pt")
            metrics_path = str(Path(tmp_dir) / "metrics.json")
            pretrain_path = str(Path(tmp_dir) / "pretrain.pt")
            pretrain_model = main.SimGcdMnistModel(
                hidden_dim=16,
                projection_dim=8,
                num_prototypes=10,
            )
            torch.save(
                {"backbone_state_dict": pretrain_model.backbone_f.state_dict()},
                pretrain_path,
            )

            args = self._make_args(
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                pretrained_backbone_path=pretrain_path,
            )

            with patch.object(main, "MnistGcdDataset", _FakeMnistGcdDataset):
                exit_code = main.run_from_args(args)

            self.assertEqual(exit_code, 0)
            self.assertTrue(Path(checkpoint_path).exists())
            self.assertTrue(Path(metrics_path).exists())

    def test_run_from_args_raises_when_pretrained_backbone_key_missing(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint_path = str(Path(tmp_dir) / "model.pt")
            metrics_path = str(Path(tmp_dir) / "metrics.json")
            invalid_pretrain_path = str(Path(tmp_dir) / "invalid_pretrain.pt")
            torch.save({"unexpected_key": {}}, invalid_pretrain_path)

            args = self._make_args(
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                pretrained_backbone_path=invalid_pretrain_path,
            )

            with patch.object(main, "MnistGcdDataset", _FakeMnistGcdDataset):
                with self.assertRaises(TypeError):
                    _ = main.run_from_args(args)


if __name__ == "__main__":
    unittest.main()
