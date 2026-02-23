import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.trainer import build_optimizer, fit, train_one_epoch
from simgcd.training_config import (
    SimGcdLossConfig,
    SimGcdOptimizerConfig,
    SimGcdScheduleConfig,
)


class _TinyTrainDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, size: int, seed: int) -> None:
        generator = torch.Generator()
        generator.manual_seed(seed)
        self._size = size
        self._targets = torch.randint(0, 10, (size,), generator=generator, dtype=torch.long)
        self._is_labeled = torch.rand(size, generator=generator) < 0.5

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        observed = torch.tensor(-1, dtype=torch.long)
        if bool(self._is_labeled[index].item()):
            observed = self._targets[index]
        return {
            "view_a": torch.randn(1, 28, 28),
            "view_b": torch.randn(1, 28, 28),
            "observed_label": observed,
            "is_labeled": self._is_labeled[index],
        }


class TrainerTests(unittest.TestCase):
    def _make_loss_config(self) -> SimGcdLossConfig:
        return SimGcdLossConfig(
            lambda_balance=0.35,
            temperature_u=0.07,
            temperature_c=1.0,
            temperature_s=0.1,
            temperature_t=0.07,
            entropy_weight=0.1,
        )

    def _make_schedule_config(self) -> SimGcdScheduleConfig:
        return SimGcdScheduleConfig(
            teacher_temperature_mode="linear_warmup",
            teacher_temperature_start=0.07,
            teacher_temperature_end=0.04,
            teacher_temperature_warmup_epochs=2,
            lr_schedule_mode="constant",
        )

    def test_build_optimizer_supports_expected_names(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)

        sgd = build_optimizer(
            model=model,
            optimizer_config=SimGcdOptimizerConfig(
                optimizer_name="sgd",
                learning_rate=0.1,
                weight_decay=1e-4,
                momentum=0.9,
            ),
        )
        adamw = build_optimizer(
            model=model,
            optimizer_config=SimGcdOptimizerConfig(
                optimizer_name="adamw",
                learning_rate=1e-3,
                weight_decay=1e-4,
                momentum=0.0,
            ),
        )

        self.assertEqual(sgd.__class__.__name__, "SGD")
        self.assertEqual(adamw.__class__.__name__, "AdamW")

        with self.assertRaises(ValueError):
            _ = build_optimizer(
                model=model,
                optimizer_config=SimGcdOptimizerConfig(
                    optimizer_name="rmsprop",
                    learning_rate=1e-3,
                    weight_decay=0.0,
                    momentum=0.9,
                ),
            )

    def test_train_one_epoch_smoke_and_updates_weights(self):
        torch.manual_seed(0)
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        before = model.backbone_f[0].weight.detach().clone()

        loader = DataLoader(_TinyTrainDataset(size=24, seed=11), batch_size=8, shuffle=False)
        optimizer = build_optimizer(
            model=model,
            optimizer_config=SimGcdOptimizerConfig(
                optimizer_name="sgd",
                learning_rate=0.01,
                weight_decay=0.0,
                momentum=0.0,
            ),
        )

        metrics = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            loss_config=self._make_loss_config(),
            device="cpu",
            epoch_index=0,
        )

        self.assertEqual(metrics.epoch_index, 0)
        self.assertEqual(metrics.num_batches, 3)
        self.assertEqual(metrics.num_samples, 24)
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss_total)).item())
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss_representation)).item())
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss_classification)).item())

        after = model.backbone_f[0].weight.detach().clone()
        self.assertFalse(torch.equal(before, after))

    def test_fit_returns_history_for_each_epoch(self):
        torch.manual_seed(0)
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        loader = DataLoader(_TinyTrainDataset(size=16, seed=19), batch_size=8, shuffle=False)
        optimizer = build_optimizer(
            model=model,
            optimizer_config=SimGcdOptimizerConfig(
                optimizer_name="adamw",
                learning_rate=1e-3,
                weight_decay=1e-4,
                momentum=0.0,
            ),
        )

        history = fit(
            model=model,
            train_loader=loader,
            optimizer=optimizer,
            loss_config=self._make_loss_config(),
            schedule_config=self._make_schedule_config(),
            device="cpu",
            num_epochs=2,
            base_learning_rate=1e-3,
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].epoch_index, 0)
        self.assertEqual(history[1].epoch_index, 1)
        self.assertGreater(history[0].temperature_t, history[1].temperature_t)
        self.assertAlmostEqual(history[0].learning_rate, 1e-3, places=8)
        self.assertAlmostEqual(history[1].learning_rate, 1e-3, places=8)


if __name__ == "__main__":
    unittest.main()
