"""
Unit tests for the latent graph plot of rarl_rllib/callback.py (CustomMetricsCallback._latent_graph_image):
pair counts that do not fit the plotted bus graph (e.g. the padded substation graph of RAPPO on 36) are skipped.
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from rarl_rllib.callback import CustomMetricsCallback


class TestLatentGraphImage(unittest.TestCase):
    def setUp(self):
        self.callback = CustomMetricsCallback()
        self.callback.node_styles = [{}] * 4  # 4 plotted nodes -> 12 ordered pairs
        self.callback.powerline_edge_index = np.zeros((2, 0), dtype=int)

    def test_mismatched_pairs_are_skipped(self):
        with mock.patch("rarl_rllib.callback.visualize_graph") as plot:
            self.assertIsNone(self.callback._latent_graph_image(np.zeros(72 * 71)))
            plot.assert_not_called()

    def test_matching_pairs_are_plotted(self):
        with mock.patch("rarl_rllib.callback.visualize_graph") as plot, \
                mock.patch("rarl_rllib.callback._fig_to_chw_uint8", return_value=np.zeros((3, 2, 2))):
            self.assertIsNotNone(self.callback._latent_graph_image(np.zeros(12)))
            plot.assert_called_once()


if __name__ == "__main__":
    unittest.main()
