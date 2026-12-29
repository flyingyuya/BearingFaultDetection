import unittest

import torch

from experiments.cwru.baseline_b1 import Lightweight1DCNN


class B1ModelTests(unittest.TestCase):
    def test_model_returns_one_logit_vector_per_window(self):
        model = Lightweight1DCNN(num_classes=10)

        logits = model(torch.randn(3, 1, 4096))

        self.assertEqual(tuple(logits.shape), (3, 10))


if __name__ == "__main__":
    unittest.main()
