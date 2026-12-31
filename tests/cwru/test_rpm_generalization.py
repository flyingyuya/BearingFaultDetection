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

    def test_filterbank_evaluation_features_have_four_fixed_channels(self):
        time = np.arange(1024, dtype=np.float64) / 12_000
        record = CWRURecord(
            "Normal",
            0,
            Path("Normal.mat"),
            np.sin(2 * np.pi * 500 * time) + np.sin(2 * np.pi * 2_500 * time),
        )

        features, labels, sources, counts = build_rpm_evaluation_features(
            [record],
            ["Normal"],
            window_size=512,
            stride=512,
            method="filterbank-stft",
        )

        self.assertEqual(features.shape, (2, 4, 256, 128))
        self.assertEqual(labels.tolist(), [0, 0])
        self.assertEqual(sources, ["Normal.mat", "Normal.mat"])
        self.assertEqual(counts, {"Normal": 2})
        self.assertTrue(np.isfinite(features).all())

    def test_fmd_cwt_evaluation_features_follow_configured_mode_count(self):
        time = np.arange(1024, dtype=np.float64) / 12_000
        record = CWRURecord(
            "Normal",
            0,
            Path("Normal.mat"),
            np.sin(2 * np.pi * 500 * time)
            + 0.2 * np.sin(2 * np.pi * 2_500 * time),
        )

        features, labels, sources, counts = build_rpm_evaluation_features(
            [record],
            ["Normal"],
            window_size=512,
            stride=512,
            method="fmd-cwt",
            fmd_mode_num=3,
        )

        self.assertEqual(features.shape, (2, 3, 256, 128))
        self.assertEqual(labels.tolist(), [0, 0])
        self.assertEqual(sources, ["Normal.mat", "Normal.mat"])
        self.assertEqual(counts, {"Normal": 2})
        self.assertTrue(np.isfinite(features).all())

    def test_raw_cwt_evaluation_features_have_one_channel(self):
        time = np.arange(1024, dtype=np.float64) / 12_000
        record = CWRURecord(
            "Normal",
            0,
            Path("Normal.mat"),
            np.sin(2 * np.pi * 500 * time),
        )

        features, labels, sources, counts = build_rpm_evaluation_features(
            [record],
            ["Normal"],
            window_size=512,
            stride=512,
            method="raw-cwt",
        )

        self.assertEqual(features.shape, (2, 1, 256, 128))
        self.assertEqual(labels.tolist(), [0, 0])
        self.assertEqual(sources, ["Normal.mat", "Normal.mat"])
        self.assertEqual(counts, {"Normal": 2})
        self.assertTrue(np.isfinite(features).all())

    def test_fmd_stft_evaluation_features_have_two_mode_channels(self):
        time = np.arange(1024, dtype=np.float64) / 12_000
        record = CWRURecord(
            "Normal",
            0,
            Path("Normal.mat"),
            np.sin(2 * np.pi * 500 * time)
            + 0.2 * np.sin(2 * np.pi * 2_500 * time),
        )

        features, labels, sources, counts = build_rpm_evaluation_features(
            [record],
            ["Normal"],
            window_size=512,
            stride=512,
            method="fmd-stft",
        )

        self.assertEqual(features.shape, (2, 2, 256, 128))
        self.assertEqual(labels.tolist(), [0, 0])
        self.assertEqual(sources, ["Normal.mat", "Normal.mat"])
        self.assertEqual(counts, {"Normal": 2})
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
