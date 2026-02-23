import unittest
from pathlib import Path
import tempfile

import torch

from simgcd.evaluation import (
    collect_eval_outputs,
    compute_evaluation_report,
    save_tsne_projection_figure,
)
from simgcd.mnist_embedding_cnn import SimGcdMnistModel


class EvaluationMetricsTests(unittest.TestCase):
    def test_collect_eval_outputs_progress_on_off_match(self):
        torch.manual_seed(0)
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=5)
        batches: list[dict[str, torch.Tensor]] = [
            {
                "view_a": torch.randn(3, 1, 28, 28),
                "target": torch.tensor([0, 1, 2], dtype=torch.long),
                "is_known_class": torch.tensor([True, True, False], dtype=torch.bool),
            },
            {
                "view_a": torch.randn(2, 1, 28, 28),
                "target": torch.tensor([3, 4], dtype=torch.long),
                "is_known_class": torch.tensor([False, False], dtype=torch.bool),
            },
        ]

        outputs_without_bar = collect_eval_outputs(
            model=model,
            loader=batches,
            device="cpu",
            show_progress=False,
        )
        outputs_with_bar = collect_eval_outputs(
            model=model,
            loader=batches,
            device="cpu",
            show_progress=True,
        )

        self.assertTrue(torch.equal(outputs_without_bar.targets, outputs_with_bar.targets))
        self.assertTrue(
            torch.equal(outputs_without_bar.pred_labels, outputs_with_bar.pred_labels)
        )
        self.assertTrue(
            torch.equal(outputs_without_bar.is_known_class, outputs_with_bar.is_known_class)
        )
        self.assertTrue(
            torch.equal(outputs_without_bar.hidden_features, outputs_with_bar.hidden_features)
        )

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
                pred_labels=targets,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path=str(output),
                perplexity=5.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
                max_samples=None,
            )
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)

    def test_save_tsne_projection_figure_writes_png_with_subsampling(self):
        torch.manual_seed(0)
        hidden_features = torch.randn(20, 8)
        targets = torch.tensor([index % 4 for index in range(20)], dtype=torch.long)
        is_known = torch.tensor([index % 2 == 0 for index in range(20)], dtype=torch.bool)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output = Path(tmp_dir) / "tsne_subsampled.png"
            save_tsne_projection_figure(
                hidden_features=hidden_features,
                pred_labels=targets,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path=str(output),
                perplexity=5.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
                max_samples=10,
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
                pred_labels=targets,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path="ignored.png",
                perplexity=4.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
                max_samples=None,
            )

    def test_save_tsne_projection_figure_rejects_invalid_max_samples(self):
        hidden_features = torch.randn(8, 8)
        targets = torch.tensor([index % 4 for index in range(8)], dtype=torch.long)
        is_known = torch.tensor([True, True, False, False, True, True, False, False], dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "max_samples must be positive"):
            save_tsne_projection_figure(
                hidden_features=hidden_features,
                pred_labels=targets,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path="ignored.png",
                perplexity=3.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
                max_samples=0,
            )

    def test_save_tsne_projection_figure_perplexity_checked_after_subsampling(self):
        hidden_features = torch.randn(12, 8)
        targets = torch.tensor([index % 3 for index in range(12)], dtype=torch.long)
        is_known = torch.tensor([index % 2 == 0 for index in range(12)], dtype=torch.bool)

        with self.assertRaisesRegex(ValueError, "after t-SNE subsampling"):
            save_tsne_projection_figure(
                hidden_features=hidden_features,
                pred_labels=targets,
                targets=targets,
                is_known_class=is_known,
                known_classes=[0, 1],
                output_path="ignored.png",
                perplexity=6.0,
                learning_rate=100.0,
                max_iter=500,
                random_state=7,
                max_samples=6,
            )


if __name__ == "__main__":
    unittest.main()
