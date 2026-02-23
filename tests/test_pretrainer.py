import unittest

import torch
from torch.utils.data import DataLoader, Dataset

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.pretrainer import (
    build_pretrain_optimizer,
    fit_pretrain,
    train_one_pretrain_epoch,
)
from simgcd.training_config import (
    SimGcdPretrainLossConfig,
    SimGcdPretrainOptimizerConfig,
)


class _TinyPretrainDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        del index
        return {
            "view_a": torch.randn(1, 28, 28),
            "view_b": torch.randn(1, 28, 28),
        }


class PretrainerTests(unittest.TestCase):
    def _make_loss_config(self) -> SimGcdPretrainLossConfig:
        return SimGcdPretrainLossConfig(temperature_u=0.07)

    def test_build_pretrain_optimizer_supports_expected_names(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        sgd = build_pretrain_optimizer(
            model=model,
            optimizer_config=SimGcdPretrainOptimizerConfig(
                optimizer_name="sgd",
                learning_rate=0.1,
                weight_decay=1e-4,
                momentum=0.9,
            ),
        )
        adamw = build_pretrain_optimizer(
            model=model,
            optimizer_config=SimGcdPretrainOptimizerConfig(
                optimizer_name="adamw",
                learning_rate=1e-3,
                weight_decay=1e-4,
                momentum=0.0,
            ),
        )
        self.assertEqual(sgd.__class__.__name__, "SGD")
        self.assertEqual(adamw.__class__.__name__, "AdamW")
        with self.assertRaises(ValueError):
            _ = build_pretrain_optimizer(
                model=model,
                optimizer_config=SimGcdPretrainOptimizerConfig(
                    optimizer_name="rmsprop",
                    learning_rate=1e-3,
                    weight_decay=0.0,
                    momentum=0.9,
                ),
            )

    def test_train_one_pretrain_epoch_smoke_and_updates_representation_weights(self):
        torch.manual_seed(0)
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        before_backbone = model.backbone_f[0].weight.detach().clone()
        before_projector = model.projector_g[0].weight.detach().clone()
        before_prototypes = model.prototypes_c.detach().clone()

        loader = DataLoader(_TinyPretrainDataset(size=24), batch_size=8, shuffle=False)
        optimizer = build_pretrain_optimizer(
            model=model,
            optimizer_config=SimGcdPretrainOptimizerConfig(
                optimizer_name="sgd",
                learning_rate=0.01,
                weight_decay=0.0,
                momentum=0.0,
            ),
        )
        metrics = train_one_pretrain_epoch(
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
        self.assertTrue(torch.isfinite(torch.tensor(metrics.loss_representation)).item())

        after_backbone = model.backbone_f[0].weight.detach().clone()
        after_projector = model.projector_g[0].weight.detach().clone()
        after_prototypes = model.prototypes_c.detach().clone()
        self.assertFalse(torch.equal(before_backbone, after_backbone))
        self.assertFalse(torch.equal(before_projector, after_projector))
        self.assertTrue(torch.equal(before_prototypes, after_prototypes))

    def test_fit_pretrain_returns_history_for_each_epoch(self):
        torch.manual_seed(0)
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        loader = DataLoader(_TinyPretrainDataset(size=16), batch_size=8, shuffle=False)
        optimizer = build_pretrain_optimizer(
            model=model,
            optimizer_config=SimGcdPretrainOptimizerConfig(
                optimizer_name="adamw",
                learning_rate=1e-3,
                weight_decay=1e-4,
                momentum=0.0,
            ),
        )
        history = fit_pretrain(
            model=model,
            train_loader=loader,
            optimizer=optimizer,
            loss_config=self._make_loss_config(),
            device="cpu",
            num_epochs=2,
            base_learning_rate=1e-3,
        )
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].epoch_index, 0)
        self.assertEqual(history[1].epoch_index, 1)
        self.assertAlmostEqual(history[0].learning_rate, 1e-3, places=8)
        self.assertAlmostEqual(history[1].learning_rate, 1e-3, places=8)


if __name__ == "__main__":
    unittest.main()
