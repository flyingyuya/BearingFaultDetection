import unittest
from pathlib import Path

import numpy as np

from data.cwru.pipeline import CWRURecord
from data.cwru.preprocess import (
    build_split_manifest,
    fit_feature_normalization,
    fixed_filterbank_components,
    log_magnitude_stft,
)


class PreprocessCWRUTests(unittest.TestCase):
    def test_stft_has_fixed_frequency_and_time_dimensions(self):
        signal = np.random.default_rng(7).standard_normal(4096)
        feature = log_magnitude_stft(signal)

        self.assertEqual(feature.shape, (256, 128))
        self.assertTrue(np.isfinite(feature).all())
        self.assertGreaterEqual(float(feature.min()), 0.0)

    def test_stft_rejects_invalid_window_configuration(self):
        with self.assertRaisesRegex(ValueError, "Invalid STFT"):
            log_magnitude_stft(np.zeros(128))

    def test_feature_normalization_is_per_channel(self):
        features = np.zeros((2, 2, 3, 4), dtype=np.float32)
        features[:, 0] = 2.0
        features[:, 1] = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

        mean, std = fit_feature_normalization(features)

        np.testing.assert_allclose(mean, [2.0, 11.5])
        np.testing.assert_allclose(std, [1.0, np.std(np.arange(24))])

    def test_fixed_filterbank_has_fixed_channels_and_isolates_frequency_bands(self):
        sample_rate = 12_000
        time = np.arange(12_000, dtype=np.float64) / sample_rate
        signal = np.sin(2 * np.pi * 500 * time) + np.sin(
            2 * np.pi * 2_500 * time
        )

        components = fixed_filterbank_components(signal, sample_rate=sample_rate)

        self.assertEqual(components.shape, (4, signal.size))
        energies = np.mean(components**2, axis=1)
        self.assertGreater(energies[0], energies[1] * 5)
        self.assertGreater(energies[2], energies[1] * 5)
        self.assertTrue(np.isfinite(components).all())

    def test_fixed_filterbank_rejects_noncontiguous_bands(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            fixed_filterbank_components(
                np.zeros(4096), bands_hz=((0.0, 500.0), (600.0, 5900.0))
            )

    def test_split_manifest_records_guarded_ranges_and_window_starts(self):
        record = CWRURecord(
            class_name="Normal",
            label=0,
            path=Path("CWRU/NormalBaseline/1797/Normal.mat"),
            signal=np.zeros(20_000),
        )

        manifest = build_split_manifest([record], window_size=1_000, stride=500)

        self.assertEqual(manifest["records"][0]["rpm"], "1797")
        splits = manifest["records"][0]["splits"]
        self.assertLess(
            splits["train"]["range_stop_exclusive"],
            splits["validation"]["range_start"],
        )
        self.assertLess(
            splits["validation"]["range_stop_exclusive"],
            splits["test"]["range_start"],
        )
        for split in splits.values():
            self.assertGreater(split["window_count"], 0)
            self.assertEqual(split["window_count"], len(split["window_starts"]))
            self.assertTrue(
                all(
                    split["range_start"] <= start
                    and start + manifest["window_size"]
                    <= split["range_stop_exclusive"]
                    for start in split["window_starts"]
                )
            )


if __name__ == "__main__":
    unittest.main()
