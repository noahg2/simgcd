import unittest

import torch

from simgcd.mnist_embedding_cnn import MnistEmbeddingCnn


class MnistEmbeddingCnnTests(unittest.TestCase):
    def test_forward_output_shape_matches_embedding_dim(self):
        model = MnistEmbeddingCnn(embedding_dim=64)
        images = torch.randn(8, 1, 28, 28)
        embeddings = model(images)
        self.assertEqual(tuple(embeddings.shape), (8, 64))

    def test_invalid_embedding_dim_raises(self):
        with self.assertRaises(ValueError):
            _ = MnistEmbeddingCnn(embedding_dim=0)
        with self.assertRaises(ValueError):
            _ = MnistEmbeddingCnn(embedding_dim=-8)

    def test_invalid_input_rank_raises(self):
        model = MnistEmbeddingCnn(embedding_dim=16)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(1, 28, 28))

    def test_invalid_input_channel_raises(self):
        model = MnistEmbeddingCnn(embedding_dim=16)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(4, 3, 28, 28))

    def test_invalid_spatial_size_raises(self):
        model = MnistEmbeddingCnn(embedding_dim=16)
        with self.assertRaises(ValueError):
            _ = model(torch.randn(4, 1, 32, 32))

    def test_same_weights_same_input_same_output_eval(self):
        torch.manual_seed(7)
        model = MnistEmbeddingCnn(embedding_dim=32)
        model.eval()
        images = torch.randn(5, 1, 28, 28)
        with torch.no_grad():
            output_a = model(images)
            output_b = model(images)
        self.assertTrue(torch.equal(output_a, output_b))


if __name__ == "__main__":
    unittest.main()
