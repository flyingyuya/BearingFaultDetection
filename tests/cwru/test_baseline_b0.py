import unittest

import numpy as np

from experiments.cwru.baseline_b0 import (
    FEATURE_NAMES,
    extract_time_domain_features,
)


class B0FeatureTests(unittest.TestCase):
    def test_extracts_finite_features_for_periodic_signal(self):
        signal = np.sin(np.linspace(0, 16 * np.pi, 4096))

        features = extract_time_domain_features(signal)

        self.assertEqual(features.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(features).all())
        self.assertAlmostEqual(features[0], 0.0, places=3)
        self.assertGreater(features[1], 0.0)
        self.assertGreater(features[7], 1.0)

    def test_rejects_invalid_and_constant_windows(self):
        with self.assertRaisesRegex(ValueError, "length >= 3"):
            extract_time_domain_features(np.array([1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "constant window"):
            extract_time_domain_features(np.ones(8))
        with self.assertRaisesRegex(ValueError, "finite 1D"):
            extract_time_domain_features(np.array([0.0, np.nan, 1.0]))


if __name__ == "__main__":
    unittest.main()
