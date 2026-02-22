import unittest

import torch

from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.train_step import compute_simgcd_losses
from simgcd.training_config import SimGcdLossConfig


class TrainStepTests(unittest.TestCase):
    def _make_loss_config(self) -> SimGcdLossConfig:
        return SimGcdLossConfig(
            lambda_balance=0.35,
            temperature_u=0.07,
            temperature_c=1.0,
            temperature_s=0.1,
            temperature_t=0.07,
            entropy_weight=0.1,
        )

    def _make_batch(self, batch_size: int, labeled_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        torch.manual_seed(123)
        targets = torch.randint(0, 10, (batch_size,), dtype=torch.long)
        observed = torch.full((batch_size,), -1, dtype=torch.long)
        observed[labeled_mask] = targets[labeled_mask]
        return {
            "view_a": torch.randn(batch_size, 1, 28, 28),
            "view_b": torch.randn(batch_size, 1, 28, 28),
            "observed_label": observed,
            "is_labeled": labeled_mask,
        }

    def test_compute_returns_finite_scalar_losses(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        labeled_mask = torch.tensor(
            [True, True, False, True, False, True, False, False], dtype=torch.bool
        )
        batch = self._make_batch(batch_size=8, labeled_mask=labeled_mask)

        breakdown = compute_simgcd_losses(
            model=model,
            batch=batch,
            loss_config=self._make_loss_config(),
        )

        self.assertEqual(breakdown.loss_total.ndim, 0)
        self.assertEqual(breakdown.loss_representation.ndim, 0)
        self.assertEqual(breakdown.loss_classification.ndim, 0)
        self.assertTrue(torch.isfinite(breakdown.loss_total).item())
        self.assertTrue(torch.isfinite(breakdown.loss_representation).item())
        self.assertTrue(torch.isfinite(breakdown.loss_classification).item())
        self.assertEqual(breakdown.batch_size, 8)
        self.assertEqual(breakdown.labeled_count, 4)

    def test_no_labeled_samples_sets_supervised_losses_to_zero(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        labeled_mask = torch.zeros(8, dtype=torch.bool)
        batch = self._make_batch(batch_size=8, labeled_mask=labeled_mask)

        breakdown = compute_simgcd_losses(
            model=model,
            batch=batch,
            loss_config=self._make_loss_config(),
        )

        expected_zero = torch.zeros((), dtype=breakdown.loss_total.dtype)
        torch.testing.assert_close(
            breakdown.loss_supervised_representation.detach().cpu(),
            expected_zero,
            rtol=0.0,
            atol=0.0,
        )
        torch.testing.assert_close(
            breakdown.loss_supervised_classification.detach().cpu(),
            expected_zero,
            rtol=0.0,
            atol=0.0,
        )
        self.assertEqual(breakdown.labeled_count, 0)

    def test_backward_populates_model_gradients(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        labeled_mask = torch.tensor(
            [True, False, True, False, True, False, False, True], dtype=torch.bool
        )
        batch = self._make_batch(batch_size=8, labeled_mask=labeled_mask)

        breakdown = compute_simgcd_losses(
            model=model,
            batch=batch,
            loss_config=self._make_loss_config(),
        )
        breakdown.loss_total.backward()

        self.assertIsNotNone(model.backbone_f[0].weight.grad)
        self.assertIsNotNone(model.projector_g[0].weight.grad)
        self.assertIsNotNone(model.prototypes_c.grad)
        self.assertGreater(model.backbone_f[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.projector_g[0].weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.prototypes_c.grad.abs().sum().item(), 0.0)

    def test_labeled_entries_with_negative_observed_label_raise(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=16, num_prototypes=10)
        labeled_mask = torch.tensor([True, False, False, False], dtype=torch.bool)
        batch = self._make_batch(batch_size=4, labeled_mask=labeled_mask)
        batch["observed_label"][0] = -1

        with self.assertRaises(ValueError):
            _ = compute_simgcd_losses(
                model=model,
                batch=batch,
                loss_config=self._make_loss_config(),
            )


if __name__ == "__main__":
    unittest.main()
