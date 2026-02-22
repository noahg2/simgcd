import unittest

import torch

from simgcd.evaluation import compute_evaluation_report


class EvaluationMetricsTests(unittest.TestCase):
    def test_acc_hungarian_perfect_under_permutation(self):
        targets = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        pred_labels = torch.tensor([2, 2, 0, 0, 1, 1], dtype=torch.long)
        is_known = torch.tensor([True, True, True, True, False, False], dtype=torch.bool)

        report = compute_evaluation_report(
            targets=targets,
            pred_labels=pred_labels,
            is_known_class=is_known,
            known_classes=[0, 1],
        )

        self.assertAlmostEqual(report.all_metrics.acc, 1.0, places=7)
        self.assertAlmostEqual(report.old_metrics.acc, 1.0, places=7)
        self.assertAlmostEqual(report.new_metrics.acc, 1.0, places=7)
        self.assertGreaterEqual(report.all_metrics.nmi, 0.99)
        self.assertGreaterEqual(report.all_metrics.ari, 0.99)

    def test_global_assignment_then_slice_old_new(self):
        targets = torch.tensor([0, 0, 0, 1, 2, 2], dtype=torch.long)
        pred_labels = torch.zeros_like(targets)
        is_known = torch.tensor([True, True, True, True, False, False], dtype=torch.bool)

        report = compute_evaluation_report(
            targets=targets,
            pred_labels=pred_labels,
            is_known_class=is_known,
            known_classes=[0, 1],
        )

        self.assertEqual(report.global_assignment[0], 0)
        self.assertAlmostEqual(report.all_metrics.acc, 0.5, places=7)
        self.assertAlmostEqual(report.old_metrics.acc, 0.75, places=7)
        self.assertAlmostEqual(report.new_metrics.acc, 0.0, places=7)

    def test_nmi_ari_bounds_and_identity_case(self):
        targets = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        pred_labels = torch.tensor([0, 1, 1, 1, 2, 0], dtype=torch.long)
        is_known = torch.tensor([True, True, True, True, False, False], dtype=torch.bool)

        report = compute_evaluation_report(
            targets=targets,
            pred_labels=pred_labels,
            is_known_class=is_known,
            known_classes=[0, 1],
        )

        for split_metrics in [report.all_metrics, report.old_metrics, report.new_metrics]:
            self.assertGreaterEqual(split_metrics.nmi, 0.0)
            self.assertLessEqual(split_metrics.nmi, 1.0)
            self.assertGreaterEqual(split_metrics.ari, -1.0)
            self.assertLessEqual(split_metrics.ari, 1.0)

        perfect = compute_evaluation_report(
            targets=targets,
            pred_labels=targets.clone(),
            is_known_class=is_known,
            known_classes=[0, 1],
        )
        self.assertAlmostEqual(perfect.all_metrics.nmi, 1.0, places=7)
        self.assertAlmostEqual(perfect.all_metrics.ari, 1.0, places=7)

    def test_subset_empty_raises_clear_error(self):
        targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        pred_labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        is_known = torch.ones(4, dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "new subset has zero samples"):
            compute_evaluation_report(
                targets=targets,
                pred_labels=pred_labels,
                is_known_class=is_known,
                known_classes=[0, 1, 2, 3],
            )


if __name__ == "__main__":
    unittest.main()
