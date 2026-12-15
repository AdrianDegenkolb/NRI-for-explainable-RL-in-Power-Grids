"""
Unit tests for analysis/training_time.py.

Tests are organised by class:
  - TestUnsmoothWindowMean
"""
from __future__ import annotations

import unittest

import numpy as np

from analysis.training_time import unsmooth_window_mean


def window_means(values: np.ndarray, window: int) -> np.ndarray:
    """Running mean over the last `window` values, as RLlib's `_Timer.mean` reports it."""
    return np.array([values[max(0, k - window + 1):k + 1].mean() for k in range(len(values))])


class TestUnsmoothWindowMean(unittest.TestCase):
    def test_recovers_values_before_and_after_window_fills(self):
        values = np.random.default_rng(0).uniform(0.1, 300.0, size=40)
        recovered = unsmooth_window_mean(window_means(values, window=10), window=10)
        np.testing.assert_allclose(recovered, values, rtol=1e-9)

    def test_rounded_means_stay_close(self):
        values = np.random.default_rng(1).uniform(0.1, 300.0, size=200)
        rounded = np.round(window_means(values, window=10) * 1000, 3) / 1000  # RLlib logs ms with 3 decimals
        recovered = unsmooth_window_mean(rounded, window=10)
        self.assertLess(np.abs(recovered - values).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
