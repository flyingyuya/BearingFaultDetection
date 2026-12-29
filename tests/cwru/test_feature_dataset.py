import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data.cwru.dataset import CWRUFeatureDataset


class CWRUFeatureDatasetTests(unittest.TestCase):
    def test_validation_uses_saved_training_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(
                json.dumps({"normalization_fit_split": "train"}), encoding="utf-8"
            )
            np.savez_compressed(
                root / "normalization.npz",
                mean=np.array([2.0]),
                std=np.array([2.0]),
            )
            np.savez_compressed(
                root / "validation.npz",
                features=np.full((1, 1, 2, 3), 6.0, dtype=np.float32),
                labels=np.array([4], dtype=np.int64),
            )

            dataset = CWRUFeatureDataset(root, "validation")
            features, label = dataset[0]

        self.assertEqual(features.shape, (1, 2, 3))
        self.assertTrue((features == 2.0).all())
        self.assertEqual(label.item(), 4)

    def test_rejects_normalization_not_fitted_on_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(
                json.dumps({"normalization_fit_split": "all"}), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "training split"):
                CWRUFeatureDataset(root, "validation")


if __name__ == "__main__":
    unittest.main()
