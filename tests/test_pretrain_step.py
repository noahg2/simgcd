import unittest

import torch

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.pretrain_step import compute_pretrain_loss
from simgcd.training_config import SimGcdPretrainLossConfig


class PretrainStepTests(unittest.TestCase):
    def _make_loss_config(self) -> SimGcdPretrainLossConfig:
        return SimGcdPretrainLossConfig(temperature_u=0.07)

    def test_compute_returns_finite_scalar_loss(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        batch = {
            "view_a": torch.randn(8, 1, 28, 28),
            "view_b": torch.randn(8, 1, 28, 28),
        }
        breakdown = compute_pretrain_loss(
            model=model,
            batch=batch,
            loss_config=self._make_loss_config(),
        )
        self.assertEqual(breakdown.loss_representation.ndim, 0)
        self.assertTrue(torch.isfinite(breakdown.loss_representation).item())
        self.assertEqual(breakdown.batch_size, 8)

    def test_backward_populates_backbone_and_projector_gradients_only(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        batch = {
            "view_a": torch.randn(8, 1, 28, 28),
            "view_b": torch.randn(8, 1, 28, 28),
        }
        breakdown = compute_pretrain_loss(
            model=model,
            batch=batch,
            loss_config=self._make_loss_config(),
        )
        breakdown.loss_representation.backward()

        self.assertIsNotNone(model.backbone_f[0].weight.grad)
        self.assertIsNotNone(model.projector_g[0].weight.grad)
        self.assertGreater(model.backbone_f[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.projector_g[0].weight.grad.abs().sum().item(), 0.0)
        self.assertIsNone(model.prototypes_c.grad)

    def test_batch_size_one_raises(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        batch = {
            "view_a": torch.randn(1, 1, 28, 28),
            "view_b": torch.randn(1, 1, 28, 28),
        }
        with self.assertRaises(ValueError):
            _ = compute_pretrain_loss(
                model=model,
                batch=batch,
                loss_config=self._make_loss_config(),
            )


if __name__ == "__main__":
    unittest.main()
