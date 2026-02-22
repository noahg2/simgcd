import unittest

import torch

from simgcd.mnist_augmentations import MnistAugmentationConfig, build_mnist_pair_transform


class MnistAugmentationsTests(unittest.TestCase):
    def _make_config(self) -> MnistAugmentationConfig:
        return MnistAugmentationConfig(
            rotation_degrees=15.0,
            translate_x_fraction=0.1,
            translate_y_fraction=0.1,
            scale_min=0.9,
            scale_max=1.1,
            shear_degrees=8.0,
            blur_probability=0.3,
            blur_kernel_size=3,
            blur_sigma_min=0.1,
            blur_sigma_max=1.0,
            normalize_mean=0.1307,
            normalize_std=0.3081,
        )

    def test_pair_transform_returns_expected_shape_and_dtype(self):
        transform = build_mnist_pair_transform(self._make_config())
        image = torch.rand(1, 28, 28, dtype=torch.float32)
        output = transform(image)
        self.assertEqual(tuple(output.shape), (1, 28, 28))
        self.assertEqual(output.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output).all().item())

    def test_transform_is_stochastic_for_same_input(self):
        transform = build_mnist_pair_transform(self._make_config())
        image = torch.rand(1, 28, 28, dtype=torch.float32)
        first = transform(image)
        second = transform(image)
        self.assertFalse(torch.equal(first, second))

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            _ = build_mnist_pair_transform(
                MnistAugmentationConfig(
                    rotation_degrees=-1.0,
                    translate_x_fraction=0.1,
                    translate_y_fraction=0.1,
                    scale_min=0.9,
                    scale_max=1.1,
                    shear_degrees=8.0,
                    blur_probability=0.3,
                    blur_kernel_size=3,
                    blur_sigma_min=0.1,
                    blur_sigma_max=1.0,
                    normalize_mean=0.1307,
                    normalize_std=0.3081,
                )
            )


if __name__ == "__main__":
    unittest.main()
