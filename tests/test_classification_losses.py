import unittest

import torch
import torch.nn.functional as nnf

from simgcd.classification_losses import (
    supervised_classification_loss,
    unsupervised_classification_loss,
)


def _prototype_cosine_logits(hidden_features: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    hidden_norm = nnf.normalize(hidden_features, dim=1)
    proto_norm = nnf.normalize(prototypes, dim=1)
    return hidden_norm @ proto_norm.transpose(0, 1)


class ClassificationLossesTests(unittest.TestCase):
    def test_supervised_returns_scalar_finite(self):
        hidden_a = torch.randn(6, 4)
        hidden_b = torch.randn(6, 4)
        prototypes = torch.randn(5, 4)
        labels = torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long)

        loss = supervised_classification_loss(
            hidden_features_view_a_labeled=hidden_a,
            hidden_features_view_b_labeled=hidden_b,
            prototypes=prototypes,
            labels_labeled=labels,
            temperature_s=0.1,
        )

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_supervised_matches_manual_small_case(self):
        hidden_a = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        )
        hidden_b = torch.tensor(
            [
                [1.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        prototypes = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        labels = torch.tensor([0, 1, 1], dtype=torch.long)
        temperature_s = 0.2

        logits_a = _prototype_cosine_logits(hidden_a, prototypes)
        logits_b = _prototype_cosine_logits(hidden_b, prototypes)
        log_probs_a = nnf.log_softmax(logits_a / temperature_s, dim=1)
        log_probs_b = nnf.log_softmax(logits_b / temperature_s, dim=1)
        nll_a = -log_probs_a.gather(1, labels.unsqueeze(1)).squeeze(1)
        nll_b = -log_probs_b.gather(1, labels.unsqueeze(1)).squeeze(1)
        expected = 0.5 * (nll_a.mean() + nll_b.mean())

        actual = supervised_classification_loss(
            hidden_features_view_a_labeled=hidden_a,
            hidden_features_view_b_labeled=hidden_b,
            prototypes=prototypes,
            labels_labeled=labels,
            temperature_s=temperature_s,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_empty_labeled_batch_returns_zero(self):
        hidden_a = torch.zeros(0, 4)
        hidden_b = torch.zeros(0, 4)
        prototypes = torch.randn(3, 4)
        labels = torch.zeros(0, dtype=torch.long)

        loss = supervised_classification_loss(
            hidden_features_view_a_labeled=hidden_a,
            hidden_features_view_b_labeled=hidden_b,
            prototypes=prototypes,
            labels_labeled=labels,
            temperature_s=0.1,
        )
        expected = torch.zeros((), dtype=hidden_a.dtype, device=hidden_a.device)
        torch.testing.assert_close(loss, expected, rtol=0.0, atol=0.0)

    def test_unsupervised_returns_scalar_finite(self):
        hidden_a = torch.randn(5, 3)
        hidden_b = torch.randn(5, 3)
        prototypes = torch.randn(4, 3)

        loss = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=prototypes,
            temperature_s=0.2,
            temperature_t=0.1,
            entropy_weight=0.1,
        )

        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_unsupervised_matches_manual_small_case(self):
        hidden_a = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        hidden_b = torch.tensor(
            [
                [1.0, 1.0],
                [1.0, 0.0],
            ]
        )
        prototypes = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        )
        temperature_s = 0.2
        temperature_t = 0.1
        entropy_weight = 0.25

        logits_a = _prototype_cosine_logits(hidden_a, prototypes)
        logits_b = _prototype_cosine_logits(hidden_b, prototypes)
        log_p_a = nnf.log_softmax(logits_a / temperature_s, dim=1)
        log_p_b = nnf.log_softmax(logits_b / temperature_s, dim=1)
        p_a = log_p_a.exp()
        p_b = log_p_b.exp()
        q_a = nnf.softmax(logits_a / temperature_t, dim=1)
        q_b = nnf.softmax(logits_b / temperature_t, dim=1)

        ce_b_to_a = -(q_b * log_p_a).sum(dim=1).mean()
        ce_a_to_b = -(q_a * log_p_b).sum(dim=1).mean()
        distill = 0.5 * (ce_b_to_a + ce_a_to_b)
        p_bar = 0.5 * (p_a.mean(dim=0) + p_b.mean(dim=0))
        entropy = -(p_bar * torch.log(p_bar.clamp_min(1e-12))).sum()
        me_max = -entropy + torch.log(torch.tensor(float(prototypes.shape[0])))
        expected = distill + entropy_weight * me_max

        actual = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=prototypes,
            temperature_s=temperature_s,
            temperature_t=temperature_t,
            entropy_weight=entropy_weight,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_unsupervised_teacher_targets_are_detached(self):
        hidden_a = torch.randn(4, 3, requires_grad=True)
        hidden_b = torch.randn(4, 3, requires_grad=True)
        prototypes = torch.randn(5, 3, requires_grad=True)

        loss_from_api = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=prototypes,
            temperature_s=0.2,
            temperature_t=0.1,
            entropy_weight=0.15,
        )
        grads_from_api = torch.autograd.grad(
            loss_from_api,
            (hidden_a, hidden_b, prototypes),
            retain_graph=True,
        )

        logits_a = _prototype_cosine_logits(hidden_a, prototypes)
        logits_b = _prototype_cosine_logits(hidden_b, prototypes)
        log_p_a = nnf.log_softmax(logits_a / 0.2, dim=1)
        log_p_b = nnf.log_softmax(logits_b / 0.2, dim=1)
        p_a = log_p_a.exp()
        p_b = log_p_b.exp()
        q_a = nnf.softmax(logits_a / 0.1, dim=1).detach()
        q_b = nnf.softmax(logits_b / 0.1, dim=1).detach()
        ce_b_to_a = -(q_b * log_p_a).sum(dim=1).mean()
        ce_a_to_b = -(q_a * log_p_b).sum(dim=1).mean()
        distill = 0.5 * (ce_b_to_a + ce_a_to_b)
        p_bar = 0.5 * (p_a.mean(dim=0) + p_b.mean(dim=0))
        entropy = -(p_bar * torch.log(p_bar.clamp_min(1e-12))).sum()
        me_max = -entropy + torch.log(torch.tensor(float(prototypes.shape[0])))
        detached_reference = distill + 0.15 * me_max
        grads_from_detached_reference = torch.autograd.grad(
            detached_reference,
            (hidden_a, hidden_b, prototypes),
        )

        for grad_from_api, grad_from_reference in zip(
            grads_from_api, grads_from_detached_reference
        ):
            torch.testing.assert_close(
                grad_from_api, grad_from_reference, rtol=1e-6, atol=1e-6
            )

    def test_unsupervised_matches_reference_distill_plus_memax(self):
        from ref.model import DistillLoss

        torch.manual_seed(11)
        hidden_a = torch.randn(5, 4)
        hidden_b = torch.randn(5, 4)
        prototypes = torch.randn(6, 4)
        temperature_s = 0.1
        temperature_t = 0.07
        entropy_weight = 2.0

        logits_a = _prototype_cosine_logits(hidden_a, prototypes)
        logits_b = _prototype_cosine_logits(hidden_b, prototypes)
        student_out = torch.cat([logits_a, logits_b], dim=0)

        reference_distill = DistillLoss(
            warmup_teacher_temp_epochs=1,
            nepochs=1,
            ncrops=2,
            warmup_teacher_temp=temperature_t,
            teacher_temp=temperature_t,
            student_temp=temperature_s,
        )
        cluster_loss = reference_distill(student_out, student_out.detach(), epoch=0)
        avg_probs = (student_out / temperature_s).softmax(dim=1).mean(dim=0)
        me_max = -torch.sum(torch.log(avg_probs ** (-avg_probs))) + torch.log(
            torch.tensor(float(prototypes.shape[0]))
        )
        expected = cluster_loss + entropy_weight * me_max

        actual = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=prototypes,
            temperature_s=temperature_s,
            temperature_t=temperature_t,
            entropy_weight=entropy_weight,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_supervised_invalid_inputs_raise(self):
        hidden_a = torch.randn(3, 4)
        hidden_b = torch.randn(3, 4)
        prototypes = torch.randn(3, 4)
        labels = torch.tensor([0, 1, 2], dtype=torch.long)

        with self.assertRaises(ValueError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a.unsqueeze(0),
                hidden_features_view_b_labeled=hidden_b,
                prototypes=prototypes,
                labels_labeled=labels,
                temperature_s=0.1,
            )
        with self.assertRaises(ValueError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a,
                hidden_features_view_b_labeled=hidden_b[:, :2],
                prototypes=prototypes,
                labels_labeled=labels,
                temperature_s=0.1,
            )
        with self.assertRaises(ValueError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a,
                hidden_features_view_b_labeled=hidden_b,
                prototypes=prototypes[:, :3],
                labels_labeled=labels,
                temperature_s=0.1,
            )
        with self.assertRaises(ValueError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a,
                hidden_features_view_b_labeled=hidden_b,
                prototypes=prototypes,
                labels_labeled=labels,
                temperature_s=0.0,
            )
        with self.assertRaises(TypeError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a,
                hidden_features_view_b_labeled=hidden_b,
                prototypes=prototypes,
                labels_labeled=labels.to(dtype=torch.float32),
                temperature_s=0.1,
            )
        with self.assertRaises(ValueError):
            _ = supervised_classification_loss(
                hidden_features_view_a_labeled=hidden_a,
                hidden_features_view_b_labeled=hidden_b,
                prototypes=prototypes,
                labels_labeled=torch.tensor([0, 1, 3], dtype=torch.long),
                temperature_s=0.1,
            )

    def test_unsupervised_invalid_inputs_raise(self):
        hidden_a = torch.randn(3, 4)
        hidden_b = torch.randn(3, 4)
        prototypes = torch.randn(3, 4)

        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a.unsqueeze(0),
                hidden_features_view_b=hidden_b,
                prototypes=prototypes,
                temperature_s=0.1,
                temperature_t=0.2,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a,
                hidden_features_view_b=hidden_b[:, :2],
                prototypes=prototypes,
                temperature_s=0.1,
                temperature_t=0.2,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a,
                hidden_features_view_b=hidden_b,
                prototypes=prototypes[:, :2],
                temperature_s=0.1,
                temperature_t=0.2,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a,
                hidden_features_view_b=hidden_b,
                prototypes=prototypes,
                temperature_s=-0.1,
                temperature_t=0.2,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a,
                hidden_features_view_b=hidden_b,
                prototypes=prototypes,
                temperature_s=0.1,
                temperature_t=0.0,
                entropy_weight=0.1,
            )
        with self.assertRaises(ValueError):
            _ = unsupervised_classification_loss(
                hidden_features_view_a=hidden_a,
                hidden_features_view_b=hidden_b,
                prototypes=prototypes,
                temperature_s=0.1,
                temperature_t=0.2,
                entropy_weight=-0.1,
            )


if __name__ == "__main__":
    unittest.main()
