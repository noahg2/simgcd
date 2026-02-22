# SimGCD MNIST (Readable Reference)

This repository contains a clear, inspectable implementation of core SimGCD components for MNIST.

## Two-view data flow

SimGCD objectives in section 4 require two random views of the same image, `(x_i, x_i')`.
`MnistGcdDataset` now emits:

- `view_a`: first augmented view
- `view_b`: second augmented view
- metadata (`target`, `observed_label`, `is_labeled`, `is_known_class`, `index`)

Representation and classification losses can consume these paired views directly after model forward passes.

## Augmentation module

`simgcd/mnist_augmentations.py` provides:

- `MnistAugmentationConfig`: explicit augmentation hyperparameters
- `build_mnist_pair_transform(config)`: one stochastic transform sampled independently for each view

No augmentation hyperparameters are hidden in defaults; all values are explicit in config construction.
