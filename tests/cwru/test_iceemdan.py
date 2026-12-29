import unittest

import numpy as np

from data.cwru.iceemdan import emd, iceemdan


class ICEEMDANTests(unittest.TestCase):
    def setUp(self):
        time = np.arange(512, dtype=np.float64) / 512
        self.signal = (
            np.sin(2 * np.pi * 8 * time)
            + 0.35 * np.sin(2 * np.pi * 40 * time)
            + 0.01 * time
        )

    def test_emd_modes_reconstruct_input(self):
        modes, _ = emd(self.signal, max_modes=4, max_iterations=50)

        self.assertEqual(modes.shape[1], self.signal.size)
        self.assertGreaterEqual(modes.shape[0], 2)
        np.testing.assert_allclose(modes.sum(axis=0), self.signal, atol=1e-12)

    def test_iceemdan_is_seeded_and_reconstructs_input(self):
        first, _ = iceemdan(
            self.signal,
            realizations=3,
            max_iterations=50,
            seed=123,
            max_modes=3,
        )
        second, _ = iceemdan(
            self.signal,
            realizations=3,
            max_iterations=50,
            seed=123,
            max_modes=3,
        )

        self.assertEqual(first.shape[1], self.signal.size)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first.sum(axis=0), self.signal, atol=1e-12)

    def test_emd_limited_modes_preserve_requested_prefix(self):
        full, _ = emd(self.signal, max_iterations=50)
        limited, _ = emd(self.signal, max_modes=2, max_iterations=50)

        np.testing.assert_allclose(limited[:-1], full[:2], atol=1e-12)

    def test_invalid_noise_realization_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            iceemdan(self.signal, realizations=0)


if __name__ == "__main__":
    unittest.main()
