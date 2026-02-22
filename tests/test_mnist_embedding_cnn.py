import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as nnf

from simgcd.classification_losses import unsupervised_classification_loss
from simgcd.mnist_embedding_cnn import SimGcdMnistModel
from simgcd.mnist_gcd_dataset import MnistGcdDataset
from simgcd.representation_losses import unsupervised_representation_loss


class FakeMNIST:
    def __init__(self, root, train, download, transform):
        del root, train, download
        self.transform = transform
        self.targets = [index % 10 for index in range(40)]
        self.images = [torch.rand(1, 28, 28) for _ in self.targets]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.images[index]
        target = self.targets[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class SimGcdMnistModelTests(unittest.TestCase):
    def test_forward_returns_hidden_and_projected_shapes(self):
        model = SimGcdMnistModel(
            hidden_dim=64,
            projection_dim=32,
            num_prototypes=10,
        )
        images = torch.randn(8, 1, 28, 28)
        hidden, projected = model(images)
        self.assertEqual(tuple(hidden.shape), (8, 64))
        self.assertEqual(tuple(projected.shape), (8, 32))

    def test_forward_backbone_shape(self):
        model = SimGcdMnistModel(
            hidden_dim=48,
            projection_dim=24,
            num_prototypes=7,
        )
        images = torch.randn(5, 1, 28, 28)
        hidden = model.forward_backbone(images)
        self.assertEqual(tuple(hidden.shape), (5, 48))

    def test_forward_projector_shape(self):
        model = SimGcdMnistModel(
            hidden_dim=48,
            projection_dim=24,
            num_prototypes=7,
        )
        hidden = torch.randn(5, 48)
        projected = model.forward_projector(hidden)
        self.assertEqual(tuple(projected.shape), (5, 24))

    def test_forward_prototypes_shape(self):
        model = SimGcdMnistModel(
            hidden_dim=48,
            projection_dim=24,
            num_prototypes=7,
        )
        hidden = torch.randn(5, 48)
        logits = model.forward_prototypes(hidden)
        self.assertEqual(tuple(logits.shape), (5, 7))

    def test_invalid_dims_raise(self):
        with self.assertRaises(ValueError):
            _ = SimGcdMnistModel(hidden_dim=0, projection_dim=16, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = SimGcdMnistModel(hidden_dim=-8, projection_dim=16, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = SimGcdMnistModel(hidden_dim=16, projection_dim=0, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = SimGcdMnistModel(hidden_dim=16, projection_dim=-4, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=1)

    def test_invalid_input_rank_raises(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(1, 28, 28))

    def test_invalid_input_channel_raises(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(4, 3, 28, 28))

    def test_invalid_spatial_size_raises(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(4, 1, 32, 32))

    def test_invalid_hidden_shape_for_projector_raises(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = model.forward_projector(torch.randn(2, 15))
        with self.assertRaises(ValueError):
            _ = model.forward_projector(torch.randn(2, 16, 1))

    def test_invalid_hidden_shape_for_prototypes_raises(self):
        model = SimGcdMnistModel(hidden_dim=16, projection_dim=8, num_prototypes=10)
        with self.assertRaises(ValueError):
            _ = model.forward_prototypes(torch.randn(2, 15))
        with self.assertRaises(ValueError):
            _ = model.forward_prototypes(torch.randn(2, 16, 1))

    def test_same_weights_same_input_same_output_eval(self):
        torch.manual_seed(7)
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=12, num_prototypes=10)
        model.eval()
        images = torch.randn(5, 1, 28, 28)
        with torch.no_grad():
            hidden_a, projected_a = model(images)
            hidden_b, projected_b = model(images)
        self.assertTrue(torch.equal(hidden_a, hidden_b))
        self.assertTrue(torch.equal(projected_a, projected_b))

    def test_gradients_flow_to_backbone_projector_and_prototypes(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=12, num_prototypes=10)
        images = torch.randn(6, 1, 28, 28)

        hidden, projected = model(images)
        logits = model.forward_prototypes(hidden)
        loss = hidden.square().mean() + projected.square().mean() + logits.square().mean()
        loss.backward()

        backbone_grad = model.backbone_f[0].weight.grad
        projector_grad = model.projector_g[0].weight.grad
        prototypes_grad = model.prototypes_c.grad
        self.assertIsNotNone(backbone_grad)
        self.assertIsNotNone(projector_grad)
        self.assertIsNotNone(prototypes_grad)
        self.assertGreater(backbone_grad.abs().sum().item(), 0.0)
        self.assertGreater(projector_grad.abs().sum().item(), 0.0)
        self.assertGreater(prototypes_grad.abs().sum().item(), 0.0)

    def test_hidden_and_projection_outputs_are_loss_compatible(self):
        model = SimGcdMnistModel(hidden_dim=32, projection_dim=12, num_prototypes=10)
        images_a = torch.randn(6, 1, 28, 28)
        images_b = torch.randn(6, 1, 28, 28)

        hidden_a, projected_a = model(images_a)
        hidden_b, projected_b = model(images_b)

        rep_loss = unsupervised_representation_loss(
            z=nnf.normalize(projected_a, dim=1),
            z_prime=nnf.normalize(projected_b, dim=1),
            temperature_u=0.1,
        )
        cls_loss = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=model.prototypes_c,
            temperature_s=0.2,
            temperature_t=0.1,
            entropy_weight=0.1,
        )

        self.assertEqual(rep_loss.ndim, 0)
        self.assertEqual(cls_loss.ndim, 0)
        self.assertTrue(torch.isfinite(rep_loss).item())
        self.assertTrue(torch.isfinite(cls_loss).item())

    def test_dataset_two_views_integrate_with_losses(self):
        with patch("simgcd.mnist_gcd_dataset.torchvision.datasets.MNIST", FakeMNIST):
            dataset = MnistGcdDataset(
                root="./ignored",
                known_classes=[0, 1, 2, 3, 4],
                labeled_fraction=0.5,
                seed=11,
                train=True,
                download=False,
                base_transform=None,
                pair_transform=lambda image: image + 0.05 * torch.randn_like(image),
            )

        batch = [dataset[index] for index in range(8)]
        images_a = torch.stack([sample["view_a"] for sample in batch], dim=0)
        images_b = torch.stack([sample["view_b"] for sample in batch], dim=0)

        model = SimGcdMnistModel(hidden_dim=32, projection_dim=12, num_prototypes=10)
        hidden_a, projected_a = model(images_a)
        hidden_b, projected_b = model(images_b)

        rep_loss = unsupervised_representation_loss(
            z=nnf.normalize(projected_a, dim=1),
            z_prime=nnf.normalize(projected_b, dim=1),
            temperature_u=0.1,
        )
        cls_loss = unsupervised_classification_loss(
            hidden_features_view_a=hidden_a,
            hidden_features_view_b=hidden_b,
            prototypes=model.prototypes_c,
            temperature_s=0.2,
            temperature_t=0.1,
            entropy_weight=0.1,
        )
        self.assertTrue(torch.isfinite(rep_loss).item())
        self.assertTrue(torch.isfinite(cls_loss).item())


if __name__ == "__main__":
    unittest.main()
