import unittest
from pathlib import Path

import numpy as np

from data.cwru.pipeline import CWRURecord
from experiments.cwru.evaluate_rpm_generalization import (
    build_rpm_evaluation_features,
)


class RPMGeneralizationTests(unittest.TestCase):
    def test_uses_all_windows_from_each_held_out_record(self):
        records = [
            CWRURecord(
                "Normal",
                0,
                Path("Normal.mat"),
                np.sin(np.linspace(0, 20, 1024)),
            ),
            CWRURecord(
                "Ball_007",
                1,
                Path("Ball.mat"),
                np.cos(np.linspace(0, 20, 1024)),
            ),
        ]

        features, labels, sources, counts = build_rpm_evaluation_features(
            records,
            ["Normal", "Ball_007"],
            window_size=512,
            stride=512,
        )

        self.assertEqual(features.shape, (4, 1, 256, 128))
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        self.assertEqual(counts, {"Normal": 2, "Ball_007": 2})
        self.assertEqual(sources, ["Normal.mat", "Normal.mat", "Ball.mat", "Ball.mat"])

    def test_rejects_target_records_with_different_class_mapping(self):
        record = CWRURecord("Ball_007", 0, Path("Ball.mat"), np.ones(4096))

        with self.assertRaisesRegex(ValueError, "class names/order"):
            build_rpm_evaluation_features([record], ["Normal"])


if __name__ == "__main__":
    unittest.main()
