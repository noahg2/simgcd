import unittest

import torch
import torch.nn.functional as nnf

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

        batch_size = z.shape[0]
        features = nnf.normalize(torch.cat([z, z_prime], dim=0), dim=1)
        two_b = 2 * batch_size

        sample_ids = torch.arange(batch_size)
        pair_ids = torch.cat([sample_ids, sample_ids], dim=0)
        positive_mask = pair_ids.unsqueeze(0) == pair_ids.unsqueeze(1)

        similarity = (features @ features.transpose(0, 1)) / temperature_u
        self_mask = torch.eye(two_b, dtype=torch.bool)
        similarity_wo_self = similarity[~self_mask].view(two_b, -1)
        positive_mask_wo_self = positive_mask[~self_mask].view(two_b, -1)
        positives = similarity_wo_self[positive_mask_wo_self].view(two_b, -1)
        negatives = similarity_wo_self[~positive_mask_wo_self].view(two_b, -1)
        logits = torch.cat([positives, negatives], dim=1)
        expected = nnf.cross_entropy(logits, torch.zeros(two_b, dtype=torch.long))

        actual = unsupervised_representation_loss(
            z=z, z_prime=z_prime, temperature_u=temperature_u
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_unsupervised_matches_reference_info_nce_implementation(self):
        from ref.model import info_nce_logits

        torch.manual_seed(3)
        z = torch.randn(5, 6)
        z_prime = torch.randn(5, 6)
        temperature_u = 0.9

        logits, labels = info_nce_logits(
            features=torch.cat([z, z_prime], dim=0),
            n_views=2,
            temperature=temperature_u,
            device="cpu",
        )
        expected = nnf.cross_entropy(logits, labels)
        actual = unsupervised_representation_loss(
            z=z,
            z_prime=z_prime,
            temperature_u=temperature_u,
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

    def test_supervised_matches_manual_supcon_style_formula(self):
        z_l = torch.nn.functional.normalize(torch.randn(4, 4), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(4, 4), dim=1)
        labels = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        temperature_c = 0.7

        features = torch.stack([z_l, z_l_prime], dim=1)  # [B_l, 2, D]
        batch_size = features.shape[0]
        contrast_count = features.shape[1]

        class_match_mask = (
            labels.contiguous().view(-1, 1) == labels.contiguous().view(1, -1)
        ).float()
        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_features = contrast_features
        anchor_count = contrast_count

        logits = (anchor_features @ contrast_features.transpose(0, 1)) / temperature_c
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        expanded_mask = class_match_mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.ones_like(expanded_mask)
        logits_mask = torch.scatter(
            logits_mask,
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1),
            0,
        )
        expanded_mask = expanded_mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        mean_log_prob_pos = (expanded_mask * log_prob).sum(1) / expanded_mask.sum(1)
        expected = (-mean_log_prob_pos).view(anchor_count, batch_size).mean()

        actual = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=temperature_c,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_matches_reference_supcon_implementation(self):
        from ref.model import SupConLoss

        torch.manual_seed(5)
        z_l = nnf.normalize(torch.randn(6, 4), dim=1)
        z_l_prime = nnf.normalize(torch.randn(6, 4), dim=1)
        labels = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
        temperature_c = 0.07

        reference = SupConLoss(
            temperature=temperature_c,
            base_temperature=temperature_c,
        )
        expected = reference(torch.stack([z_l, z_l_prime], dim=1), labels=labels)
        actual = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=temperature_c,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_singletons_still_have_positive_pair_from_other_view(self):
        z_l = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        z_l_prime = torch.nn.functional.normalize(torch.randn(3, 4), dim=1)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)

        loss = supervised_representation_loss(
            z_labeled=z_l,
            z_labeled_prime=z_l_prime,
            labels_labeled=labels,
            temperature_c=1.0,
        )

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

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
