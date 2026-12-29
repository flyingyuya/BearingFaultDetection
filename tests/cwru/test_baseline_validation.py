import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.cwru.evaluate_validation import _class_names_for_split


class ValidationCheckpointTests(unittest.TestCase):
    def test_loads_class_names_from_validation_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            labels = np.array([0, 1, 0, 1], dtype=np.int64)
            names = np.array(["Normal", "Ball", "Normal", "Ball"])
            np.savez(cache / "validation.npz", labels=labels, class_names=names)

            class_names = _class_names_for_split(cache, "validation", labels, 2)

        self.assertEqual(class_names, ["Normal", "Ball"])

    def test_rejects_labels_that_do_not_match_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            np.savez(
                cache / "validation.npz",
                labels=np.array([0, 1], dtype=np.int64),
                class_names=np.array(["Normal", "Ball"]),
            )

            with self.assertRaisesRegex(ValueError, "do not match"):
                _class_names_for_split(
                    cache, "validation", np.array([1, 0]), 2
                )


if __name__ == "__main__":
    unittest.main()
