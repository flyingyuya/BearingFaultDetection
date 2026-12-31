import unittest
from pathlib import Path

import numpy as np

from data.cwru.pipeline import CWRURecord
from data.cwru.preprocess import (
    build_split_manifest,
    fit_feature_normalization,
    fmd_cwt_features,
    fmd_cwt_config,
    fmd_stft_features,
    fixed_filterbank_components,
    log_magnitude_stft,
    raw_cwt_features,
    _sort_modes_by_spectral_centroid,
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

    def test_fmd_mode_ordering_uses_spectral_centroid(self):
        sample_rate = 12_000
        time = np.arange(1024) / sample_rate
        low = np.sin(2 * np.pi * 300 * time)
        high = np.sin(2 * np.pi * 3_000 * time)

        ordered = _sort_modes_by_spectral_centroid(
            np.stack((high, low)), sample_rate
        )

        np.testing.assert_allclose(ordered, np.stack((low, high)), atol=1e-10)

    def test_fmd_cwt_has_fixed_finite_feature_shape(self):
        sample_rate = 12_000
        time = np.arange(1024) / sample_rate
        signals = np.stack(
            (
                np.sin(2 * np.pi * 500 * time) + 0.2 * np.sin(2 * np.pi * 2_500 * time),
                np.sin(2 * np.pi * 800 * time) + 0.1 * np.sin(2 * np.pi * 1_700 * time),
            )
        )

        features = fmd_cwt_features(signals, sample_rate=sample_rate, batch_size=2)

        self.assertEqual(features.shape, (2, 2, 256, 128))
        self.assertTrue(np.isfinite(features).all())

    def test_fmd_cwt_mode_count_controls_feature_channels(self):
        sample_rate = 12_000
        time = np.arange(1024) / sample_rate
        signals = np.stack(
            (
                np.sin(2 * np.pi * 500 * time) + 0.2 * np.sin(2 * np.pi * 2_500 * time),
                np.sin(2 * np.pi * 800 * time) + 0.1 * np.sin(2 * np.pi * 1_700 * time),
            )
        )

        features = fmd_cwt_features(
            signals, sample_rate=sample_rate, batch_size=2, mode_num=3
        )

        self.assertEqual(features.shape, (2, 3, 256, 128))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(fmd_cwt_config(3)["mode_num"], 3)
        with self.assertRaisesRegex(ValueError, "mode count"):
            fmd_cwt_config(0)
        with self.assertRaisesRegex(ValueError, "cut_num"):
            fmd_cwt_config(8)
        with self.assertRaisesRegex(ValueError, "cut_num"):
            fmd_cwt_features(
                signals, sample_rate=sample_rate, batch_size=2, mode_num=8
            )

    def test_raw_cwt_has_one_fixed_finite_feature_channel(self):
        sample_rate = 12_000
        time = np.arange(1024) / sample_rate
        signals = np.stack(
            (
                np.sin(2 * np.pi * 500 * time),
                np.sin(2 * np.pi * 2_500 * time),
            )
        )

        features = raw_cwt_features(signals, sample_rate=sample_rate, batch_size=2)

        self.assertEqual(features.shape, (2, 1, 256, 128))
        self.assertTrue(np.isfinite(features).all())

    def test_fmd_stft_has_two_fixed_finite_feature_channels(self):
        sample_rate = 12_000
        time = np.arange(1024) / sample_rate
        signals = np.stack(
            (
                np.sin(2 * np.pi * 500 * time) + 0.2 * np.sin(2 * np.pi * 2_500 * time),
                np.sin(2 * np.pi * 800 * time) + 0.1 * np.sin(2 * np.pi * 1_700 * time),
            )
        )

        features = fmd_stft_features(signals, sample_rate=sample_rate)

        self.assertEqual(features.shape, (2, 2, 256, 128))
        self.assertTrue(np.isfinite(features).all())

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
