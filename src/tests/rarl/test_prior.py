"""
Unit tests for the per-state prior in rarl/prior.py and the pair mask of rarl/loss.py.

Tests are organised by class:
  - TestResolveNodeMask
  - TestBatchedPrior
  - TestKLPairMask
"""
from __future__ import annotations

import unittest

import torch

from rarl import compute_ra_kl_loss
from rarl.graph import fully_connected_edge_index
from rarl.prior import batched_prior, resolve_node_mask


def path_graph_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two graphs with 4 node slots.

    Graph 0: all 4 nodes real, lines 0-1, 1-2, 2-3 (one direction each).
    Graph 1: node 3 padded, line 0-1 in both directions, plus one padded edge entry.
    """
    edge_index = torch.tensor([[[0, 1, 2, 0], [1, 2, 3, 0]],
                               [[0, 1, 3, 0], [1, 0, 2, 0]]])
    edge_mask = torch.tensor([[True, True, True, False],
                              [True, True, False, False]])
    node_mask = torch.tensor([[True, True, True, True],
                              [True, True, True, False]])
    return edge_index, edge_mask, node_mask


def pair_index(i: int, j: int, n: int = 4) -> int:
    """Position of pair (i, j) in the order of fully_connected_edge_index(n)."""
    ei = fully_connected_edge_index(n)
    return int(((ei[0] == i) & (ei[1] == j)).nonzero())


class TestResolveNodeMask(unittest.TestCase):
    def test_missing_or_all_false_means_all_real(self):
        for mask in (None, torch.zeros(2, 3, dtype=torch.bool)):
            out = resolve_node_mask(mask, 2, 3, torch.device("cpu"))
            self.assertTrue(out.all())
            self.assertEqual(out.shape, (2, 3))

    def test_keeps_given_mask(self):
        mask = torch.tensor([[1, 0, 1]])
        self.assertEqual(resolve_node_mask(mask, 1, 3, torch.device("cpu")).tolist(), [[True, False, True]])


class TestBatchedPrior(unittest.TestCase):
    def setUp(self):
        self.prior = batched_prior(*path_graph_batch(), prob_line_edge=0.9, kappa=0.5)

    def test_shapes(self):
        self.assertEqual(self.prior.prior.shape, (2, 12, 2))
        self.assertEqual(self.prior.line_mask.shape, (2, 12))

    def test_line_mask_is_symmetric_and_masked(self):
        line = self.prior.line_mask
        self.assertTrue(line[0, pair_index(0, 1)] and line[0, pair_index(1, 0)])
        self.assertEqual(int(line[0].sum()), 6)
        self.assertEqual(int(line[1].sum()), 2)  # padded edge entry (3, 2) is ignored

    def test_pair_mask_excludes_padded_node(self):
        pairs = self.prior.pair_mask
        self.assertTrue(pairs[0].all())
        self.assertEqual(int(pairs[1].sum()), 6)  # 3 real nodes -> 3 * 2 pairs
        self.assertFalse(pairs[1, pair_index(3, 0)])

    def test_latent_probability_matches_formula(self):
        # Graph 0: n1 = 6, n0 = 6 -> p2 = (1.5 * 6 - 0.9 * 6) / 6 = 0.6
        # Graph 1: n1 = 2, n0 = 4 -> p2 = (1.5 * 2 - 0.9 * 2) / 4 = 0.3
        p_exist = self.prior.prior[..., 0]
        self.assertAlmostEqual(float(p_exist[0, pair_index(0, 2)]), 0.6, places=6)
        self.assertAlmostEqual(float(p_exist[1, pair_index(0, 2)]), 0.3, places=6)
        self.assertAlmostEqual(float(p_exist[1, pair_index(0, 1)]), 0.9, places=6)

    def test_expected_edge_count(self):
        p_exist = self.prior.prior[..., 0]
        expected = (p_exist * self.prior.pair_mask).sum(dim=1)
        torch.testing.assert_close(expected, torch.tensor([1.5 * 6, 1.5 * 2]))

    def test_rows_sum_to_one_and_clip(self):
        prior = batched_prior(*path_graph_batch(), prob_line_edge=0.0, kappa=5.0, num_edge_types=3)
        torch.testing.assert_close(prior.prior.sum(dim=-1), torch.ones(2, 12))
        self.assertLessEqual(float(prior.prior[..., :2].sum(dim=-1).max()), 1.0)


class TestKLPairMask(unittest.TestCase):
    def test_masked_pairs_do_not_change_kl(self):
        prior = batched_prior(*path_graph_batch(), prob_line_edge=0.9, kappa=0.5)
        posterior = torch.softmax(torch.randn(2, 12, 2), dim=-1)
        kl, _ = compute_ra_kl_loss(posterior, prior.prior, prior.line_mask, 1.0, 1.0, pair_mask=prior.pair_mask)
        changed = posterior.clone()
        changed[~prior.pair_mask] = torch.tensor([0.999, 0.001])
        kl_changed, _ = compute_ra_kl_loss(changed, prior.prior, prior.line_mask, 1.0, 1.0,
                                           pair_mask=prior.pair_mask)
        torch.testing.assert_close(kl, kl_changed)

    def test_no_mask_equals_all_true_mask(self):
        prior = batched_prior(*path_graph_batch(), prob_line_edge=0.9, kappa=0.5)
        posterior = torch.softmax(torch.randn(2, 12, 2), dim=-1)
        kl_default, _ = compute_ra_kl_loss(posterior, prior.prior, prior.line_mask, 0.3, 0.7)
        kl_all, _ = compute_ra_kl_loss(posterior, prior.prior, prior.line_mask, 0.3, 0.7,
                                       pair_mask=torch.ones(2, 12, dtype=torch.bool))
        torch.testing.assert_close(kl_default, kl_all)


if __name__ == "__main__":
    unittest.main()
