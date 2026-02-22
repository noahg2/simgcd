import unittest
from unittest.mock import patch

import torch

from simgcd.mnist_gcd_dataset import MnistGcdDataset


class FakeMNIST:
    def __init__(self, root, train, download, transform):
        del root, train, download
        self.transform = transform
        self.targets = (
            [0] * 10
            + [1] * 10
            + [2] * 10
            + [3] * 10
            + [4] * 10
            + [5] * 10
            + [6] * 10
            + [7] * 10
            + [8] * 10
            + [9] * 10
        )
        self.images = [torch.full((1, 28, 28), float(i)) for i in range(len(self.targets))]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.images[index]
        target = self.targets[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class MnistGcdDatasetTests(unittest.TestCase):
    def _make_dataset(self, **kwargs):
        base_kwargs = {
            "root": "./ignored",
            "known_classes": [0, 1, 2],
            "labeled_fraction": 0.5,
            "seed": 123,
            "train": True,
            "download": False,
            "base_transform": None,
            "pair_transform": lambda image: image,
        }
        base_kwargs.update(kwargs)
        with patch("simgcd.mnist_gcd_dataset.torchvision.datasets.MNIST", FakeMNIST):
            return MnistGcdDataset(**base_kwargs)

    def test_len_matches_backing_dataset(self):
        dataset = self._make_dataset()
        self.assertEqual(len(dataset), 100)

    def test_labeled_samples_are_only_from_known_classes(self):
        dataset = self._make_dataset(known_classes=[0, 1], labeled_fraction=0.4)
        for index in range(len(dataset)):
            sample = dataset[index]
            self.assertIn("view_a", sample)
            self.assertIn("view_b", sample)
            if sample["is_labeled"]:
                self.assertTrue(sample["is_known_class"])
                self.assertEqual(sample["observed_label"], sample["target"])
            else:
                self.assertEqual(sample["observed_label"], MnistGcdDataset.UNLABELED_SENTINEL)

    def test_pair_transform_is_applied_independently_to_both_views(self):
        dataset = self._make_dataset(pair_transform=lambda image: image + torch.rand_like(image))
        sample = dataset[5]
        self.assertEqual(tuple(sample["view_a"].shape), (1, 28, 28))
        self.assertEqual(tuple(sample["view_b"].shape), (1, 28, 28))
        self.assertFalse(torch.equal(sample["view_a"], sample["view_b"]))

    def test_scalar_fraction_is_applied_per_known_class(self):
        dataset = self._make_dataset(known_classes=[0, 1, 2], labeled_fraction=0.3)
        stats = dataset.get_split_stats()
        self.assertEqual(stats["per_class"][0]["labeled_count"], 3)
        self.assertEqual(stats["per_class"][1]["labeled_count"], 3)
        self.assertEqual(stats["per_class"][2]["labeled_count"], 3)
        self.assertEqual(stats["per_class"][3]["labeled_count"], 0)

    def test_dict_fraction_is_applied_per_class(self):
        dataset = self._make_dataset(
            known_classes=[0, 1, 2],
            labeled_fraction={0: 0.0, 1: 0.6, 2: 1.0},
        )
        stats = dataset.get_split_stats()
        self.assertEqual(stats["per_class"][0]["labeled_count"], 0)
        self.assertEqual(stats["per_class"][1]["labeled_count"], 6)
        self.assertEqual(stats["per_class"][2]["labeled_count"], 10)

    def test_label_mask_is_deterministic_given_seed(self):
        dataset_a = self._make_dataset(seed=11, labeled_fraction=0.5)
        dataset_b = self._make_dataset(seed=11, labeled_fraction=0.5)
        dataset_c = self._make_dataset(seed=12, labeled_fraction=0.5)

        mask_a = torch.tensor([dataset_a[i]["is_labeled"] for i in range(len(dataset_a))])
        mask_b = torch.tensor([dataset_b[i]["is_labeled"] for i in range(len(dataset_b))])
        mask_c = torch.tensor([dataset_c[i]["is_labeled"] for i in range(len(dataset_c))])

        self.assertTrue(torch.equal(mask_a, mask_b))
        self.assertFalse(torch.equal(mask_a, mask_c))

    def test_invalid_known_class_raises(self):
        with self.assertRaises(ValueError):
            self._make_dataset(known_classes=[0, 10], labeled_fraction=0.5)

    def test_duplicate_known_class_raises(self):
        with self.assertRaises(ValueError):
            self._make_dataset(known_classes=[0, 0], labeled_fraction=0.5)

    def test_invalid_scalar_fraction_raises(self):
        with self.assertRaises(ValueError):
            self._make_dataset(labeled_fraction=1.1)

    def test_dict_fraction_missing_key_raises(self):
        with self.assertRaises(ValueError):
            self._make_dataset(
                known_classes=[0, 1, 2],
                labeled_fraction={0: 0.2, 1: 0.3},
            )

    def test_dict_fraction_extra_key_raises(self):
        with self.assertRaises(ValueError):
            self._make_dataset(
                known_classes=[0, 1],
                labeled_fraction={0: 0.2, 1: 0.3, 2: 0.4},
            )


if __name__ == "__main__":
    unittest.main()
