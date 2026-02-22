import unittest

import torch

from simgcd.representation_losses import (
    supervised_representation_loss,
    unsupervised_representation_loss,
)


class RepresentationLossesTests(unittest.TestCase):
    def test_unsupervised_returns_scalar_finite(self):
        z = torch.nn.functional.normalize(torch.randn(4, 6), dim=1)
        z_prime = torch.nn.functional.normalize(torch.randn(4, 6), dim=1)

        loss = unsupervised_representation_loss(z=z, z_prime=z_prime, temperature_u=0.2)

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_unsupervised_matches_manual_small_case(self):
        z = torch.nn.functional.normalize(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                ]
            ),
            dim=1,
        )
        z_prime = torch.nn.functional.normalize(
            torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 1.0],
                    [0.0, 1.0],
                ]
            ),
            dim=1,
        )
        temperature_u = 0.5

        logits = (z @ z_prime.transpose(0, 1)) / temperature_u
        manual_terms = []
        for i in range(z.shape[0]):
            positive = logits[i, i]
            denominator_mask = torch.ones(z.shape[0], dtype=torch.bool)
            denominator_mask[i] = False
            log_den = torch.logsumexp(logits[i, denominator_mask], dim=0)
            manual_terms.append(-positive + log_den)
        expected = torch.stack(manual_terms).mean()

        actual = unsupervised_representation_loss(
            z=z, z_prime=z_prime, temperature_u=temperature_u
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_returns_scalar_finite(self):
        z_l = torch.nn.functional.normalize(torch.randn(6, 5), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(6, 5), dim=1)
        labels = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

        loss = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=1.0,
        )

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_supervised_skips_anchors_with_no_positives(self):
        z_l = torch.nn.functional.normalize(torch.randn(4, 4), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(4, 4), dim=1)
        labels = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        temperature_c = 0.7

        logits = (z_l @ z_l_prime.transpose(0, 1)) / temperature_c
        manual_anchor_losses = []
        for i in range(z_l.shape[0]):
            positive_mask = labels == labels[i]
            positive_mask[i] = False
            positive_indices = torch.nonzero(positive_mask, as_tuple=False).squeeze(1)
            if positive_indices.numel() == 0:
                continue
            denominator_mask = torch.ones(z_l.shape[0], dtype=torch.bool)
            denominator_mask[i] = False
            log_den = torch.logsumexp(logits[i, denominator_mask], dim=0)
            per_positive = -logits[i, positive_indices] + log_den
            manual_anchor_losses.append(per_positive.mean())
        expected = torch.stack(manual_anchor_losses).mean()

        actual = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=temperature_c,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_all_singletons_returns_zero(self):
        z_l = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)

        loss = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=1.0,
        )

        expected = torch.zeros((), dtype=z_l.dtype, device=z_l.device)
        torch.testing.assert_close(loss, expected, rtol=0.0, atol=0.0)

    def test_unsupervised_invalid_inputs_raise(self):
        z = torch.nn.functional.normalize(torch.randn(4, 3), dim=1)
        z_prime = torch.nn.functional.normalize(torch.randn(4, 3), dim=1)

        with self.assertRaises(ValueError):
            _ = unsupervised_representation_loss(
                z=z.unsqueeze(0),
                z_prime=z_prime,
                temperature_u=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_representation_loss(
                z=z,
                z_prime=z_prime[:, :2],
                temperature_u=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_representation_loss(
                z=z,
                z_prime=z_prime,
                temperature_u=0.0,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_representation_loss(
                z=z[:1],
                z_prime=z_prime[:1],
                temperature_u=0.1,
            )

    def test_supervised_invalid_inputs_raise(self):
        z_l = torch.nn.functional.normalize(torch.randn(4, 3), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(4, 3), dim=1)
        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

        with self.assertRaises(ValueError):
            _ = supervised_representation_loss(
                z_labeled=z_l.unsqueeze(0),
                z_labeled_prime=z_l_prime,
                labels_labeled=labels,
                temperature_c=1.0,
            )
        with self.assertRaises(ValueError):
            _ = supervised_representation_loss(
                z_labeled=z_l,
                z_labeled_prime=z_l_prime[:, :2],
                labels_labeled=labels,
                temperature_c=1.0,
            )
        with self.assertRaises(ValueError):
            _ = supervised_representation_loss(
                z_labeled=z_l,
                z_labeled_prime=z_l_prime,
                labels_labeled=labels,
                temperature_c=-0.1,
            )
        with self.assertRaises(ValueError):
            _ = supervised_representation_loss(
                z_labeled=z_l,
                z_labeled_prime=z_l_prime,
                labels_labeled=labels.unsqueeze(1),
                temperature_c=1.0,
            )
        with self.assertRaises(ValueError):
            _ = supervised_representation_loss(
                z_labeled=z_l,
                z_labeled_prime=z_l_prime,
                labels_labeled=labels[:3],
                temperature_c=1.0,
            )
        with self.assertRaises(TypeError):
            _ = supervised_representation_loss(
                z_labeled=z_l,
                z_labeled_prime=z_l_prime,
                labels_labeled=labels.to(dtype=torch.float32),
                temperature_c=1.0,
            )


if __name__ == "__main__":
    unittest.main()
