import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from data.cwru.pipeline import (
    CWRURecord,
    SignalWindow,
    fit_normalization,
    load_cwru_records,
    make_temporal_windows,
    normalize_signal,
    temporal_split_ranges,
)


class DataPipelineTests(unittest.TestCase):
    def test_loads_selected_cwru_fields_and_class_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normal_path = root / "NormalBaseline/1797/Normal.mat"
            fault_path = root / "12DriveEndFault/1797/0.007-Ball.mat"
            normal_path.parent.mkdir(parents=True)
            fault_path.parent.mkdir(parents=True)
            savemat(normal_path, {"X097_DE_time": np.arange(64.0)[:, None]})
            savemat(fault_path, {"X118_DE_time": np.arange(64.0)[:, None]})

            records = load_cwru_records(
                root,
                inches=("0.007",),
                faults=("Ball",),
                max_samples=32,
            )

        self.assertEqual(
            [(record.class_name, record.label) for record in records],
            [("Normal", 0), ("Ball_007", 1)],
        )
        np.testing.assert_array_equal(records[0].signal, np.arange(32.0))

    def test_selects_rpm_matching_normal_variable_when_mat_has_multiple(self):
        with tempfile.TemporaryDirectory() as tmp:
            normal_path = Path(tmp) / "NormalBaseline/1750/Normal.mat"
            normal_path.parent.mkdir(parents=True)
            savemat(
                normal_path,
                {
                    "X098_DE_time": np.arange(64.0)[:, None],
                    "X099_DE_time": (np.arange(64.0) + 100)[:, None],
                },
            )

            records = load_cwru_records(
                tmp,
                rpm="1750",
                inches=(),
                faults=(),
                max_samples=32,
            )

        self.assertEqual(len(records), 1)
        np.testing.assert_array_equal(records[0].signal, np.arange(32.0) + 100)

    def test_temporal_windows_are_disjoint_across_splits(self):
        signal = np.arange(120_000, dtype=np.float64)
        record = CWRURecord("test", 0, Path("test.mat"), signal)
        split_windows = make_temporal_windows(
            record, window_size=4096, stride=2048
        )

        for left_name, right_name in (
            ("train", "validation"),
            ("validation", "test"),
        ):
            left = split_windows[left_name]
            right = split_windows[right_name]
            self.assertLess(
                left[-1].start + left[-1].values.size,
                right[0].start,
            )
            self.assertTrue(all(window.split == left_name for window in left))
            self.assertTrue(all(window.split == right_name for window in right))

    def test_split_ranges_validate_ratios_and_minimum_block_size(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            temporal_split_ranges(1000, 100, 0.6, 0.2, 0.3)
        with self.assertRaisesRegex(ValueError, "at least 200"):
            temporal_split_ranges(1000, 200, 0.6, 0.2, 0.2)

    def test_normalization_is_fitted_from_training_windows(self):
        train_windows = [
            SignalWindow(
                "train", 0, Path("train.mat"), "train", 0, np.array([0.0, 2.0])
            ),
            SignalWindow(
                "train", 0, Path("train.mat"), "train", 2, np.array([0.0, 2.0])
            ),
        ]
        stats = fit_normalization(train_windows)

        self.assertEqual(stats.mean, 1.0)
        self.assertEqual(stats.std, 1.0)
        np.testing.assert_array_equal(
            normalize_signal(np.array([10.0]), stats),
            np.array([9.0], dtype=np.float32),
        )
        validation_window = SignalWindow(
            "validation", 0, Path("validation.mat"), "validation", 0, np.array([10.0])
        )
        with self.assertRaisesRegex(ValueError, "only use training windows"):
            fit_normalization([*train_windows, validation_window])
        with self.assertRaisesRegex(ValueError, "empty training split"):
            fit_normalization([])


if __name__ == "__main__":
    unittest.main()
