import tempfile
import unittest
from pathlib import Path

import numpy as np

from data.cwru.evaluate import _load_class_names, _summarize_predictions


class EvaluateCWRUTests(unittest.TestCase):
    def test_reports_top_k_and_classification_metrics(self):
        targets = np.array([0, 0, 1, 1])
        scores = np.array([[2.0, 1.0], [2.0, 1.0], [1.0, 2.0], [2.0, 1.0]])

        result = _summarize_predictions(targets, scores, ["Normal", "Fault"])

        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["top1_accuracy_percent"], 75.0)
        self.assertEqual(result["top5_accuracy_percent"], 100.0)
        self.assertEqual(result["balanced_accuracy_percent"], 75.0)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertEqual(result["per_class"][0]["class_name"], "Normal")

    def test_class_names_must_match_every_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            np.savez_compressed(
                root / "test.npz",
                labels=np.array([0, 0, 1, 1]),
                class_names=np.array(["Normal", "Normal", "Fault", "Fault"]),
            )

            class_names = _load_class_names(
                root, np.array([0, 0, 1, 1]), num_classes=2
            )

        self.assertEqual(class_names, ["Normal", "Fault"])

    def test_rejects_missing_test_class(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            np.savez_compressed(
                root / "test.npz",
                labels=np.array([0, 0]),
                class_names=np.array(["Normal", "Normal"]),
            )

            with self.assertRaisesRegex(ValueError, "every class label"):
                _load_class_names(root, np.array([0, 0]), num_classes=2)


if __name__ == "__main__":
    unittest.main()
