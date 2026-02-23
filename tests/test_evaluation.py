import unittest
from pathlib import Path
import tempfile

import torch

from simgcd.evaluation import compute_evaluation_report, save_tsne_projection_figure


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

    def test_save_tsne_projection_figure_writes_png(self):
        torch.manual_seed(0)
        hidden_features = torch.randn(12, 8)
        targets = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2], dtype=torch.long)
        is_known = torch.tensor(
            [True, True, True, True, False, False, True, True, False, True, True, False],
            dtype=torch.bool,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "tsne.png"
            save_tsne_projection_figure(
                hidden_features=hidden_features,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path=str(output),
                perplexity=5.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)

    def test_save_tsne_projection_figure_rejects_invalid_perplexity(self):
        hidden_features = torch.randn(4, 8)
        targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        is_known = torch.tensor([True, True, False, False], dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "perplexity must be < num_samples"):
            save_tsne_projection_figure(
                hidden_features=hidden_features,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path="ignored.png",
                perplexity=4.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
            )


if __name__ == "__main__":
    unittest.main()
