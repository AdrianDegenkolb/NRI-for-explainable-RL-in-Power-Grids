"""
Unit tests for node masks, graph modes and the substation readout of rarl/nn/feature_extractor.py.

Tests are organised by class:
  - TestFullyConnectedBatched
  - TestNodeMask
  - TestGraphModes
  - TestSubstationReadout
"""
from __future__ import annotations

import unittest

import torch

from rarl.graph import fully_connected_edge_index_batched, fully_connected_edge_index_per_batch
from rarl.nn.feature_extractor import RAFeatureExtractor, one_hot_argmax

N_SLOTS, BATCH, X_DIM = 4, 2, 5


def make_extractor(readout: str = "mean", n_sub: int | None = None) -> RAFeatureExtractor:
    """Small extractor in eval mode (BatchNorm uses running statistics, no dropout)."""
    torch.manual_seed(0)
    model = RAFeatureExtractor(x_dim=X_DIM, graph_max_degree=5, graph_max_path_distance=5, hidden_dim_enc=8,
                               num_layers_enc=2, num_attention_heads_enc=2, num_edge_types=2, hidden_dim_gnn=8,
                               num_layers_gnn=2, x_out_dim=3, readout=readout, n_sub=n_sub)
    return model.eval()


def graph_inputs() -> dict[str, torch.Tensor]:
    """Two graphs of 4 slots; slot 3 of graph 1 (global index 7) is padding.

    Lines: graph 0 path 0-1-2-3, graph 1 path 4-5-6 (both directions).
    """
    torch.manual_seed(1)
    lines = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)]
    edges = torch.tensor(lines + [(j, i) for i, j in lines]).T
    return {
        "x": torch.randn(BATCH * N_SLOTS, X_DIM),
        "batch": torch.arange(BATCH).repeat_interleave(N_SLOTS),
        "powerline_edge_index": edges,
        "node_mask": torch.tensor([True] * 7 + [False]),
    }


class TestFullyConnectedBatched(unittest.TestCase):
    def test_matches_per_batch_version(self):
        batch = torch.arange(3).repeat_interleave(4)
        torch.testing.assert_close(fully_connected_edge_index_batched(3, 4),
                                   fully_connected_edge_index_per_batch(batch))


class TestNodeMask(unittest.TestCase):
    def setUp(self):
        self.model = make_extractor()
        self.model.set_graph_mode("round")
        self.inputs = graph_inputs()

    def test_padded_node_features_do_not_matter(self):
        out, posterior = self.model(**self.inputs)
        changed = dict(self.inputs, x=self.inputs["x"].clone())
        changed["x"][7] = 100.0
        out_changed, posterior_changed = self.model(**changed)
        pairs = self.model.last_pair_mask
        torch.testing.assert_close(out, out_changed)
        torch.testing.assert_close(posterior[pairs], posterior_changed[pairs])

    def test_pair_mask_counts_real_pairs(self):
        self.model(**self.inputs)
        self.assertEqual(self.model.last_pair_mask.shape, (BATCH, N_SLOTS * (N_SLOTS - 1)))
        self.assertEqual(self.model.last_pair_mask.sum(dim=1).tolist(), [12, 6])

    def test_without_mask_all_pairs_count(self):
        inputs = dict(self.inputs)
        del inputs["node_mask"]
        self.model(**inputs)
        self.assertTrue(self.model.last_pair_mask.all())


class TestGraphModes(unittest.TestCase):
    def setUp(self):
        self.model = make_extractor()
        self.inputs = graph_inputs()

    def test_round_is_deterministic(self):
        self.model.set_graph_mode("round")
        out_a, _ = self.model(**self.inputs)
        out_b, _ = self.model(**self.inputs)
        torch.testing.assert_close(out_a, out_b)

    def test_dropping_absent_edges_does_not_change_output(self):
        self.model.set_graph_mode("round")  # drops absent edges
        out_round, posterior = self.model(**self.inputs)
        self.model.set_graph_mode("soft")  # keeps every pair (gradients enabled)
        out_full, _ = self.model(**self.inputs, edge_weight_override=one_hot_argmax(posterior.reshape(-1, 2)))
        torch.testing.assert_close(out_round, out_full)

    def test_sample_gives_one_hot_weights(self):
        self.model.set_graph_mode("sample")
        logits = torch.randn(10, 2)
        weights = self.model.edge_weights(logits, torch.softmax(logits, dim=-1))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(10))
        self.assertTrue(((weights == 0) | (weights == 1)).all())

    def test_soft_override_receives_gradients(self):
        self.model.set_graph_mode("soft")
        weights = torch.full((BATCH * N_SLOTS * (N_SLOTS - 1), 2), 0.5, requires_grad=True)
        out, _ = self.model(**self.inputs, edge_weight_override=weights)
        out.sum().backward()
        self.assertGreater(float(weights.grad.abs().sum()), 0.0)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self.model.set_graph_mode("hard")


class TestSubstationReadout(unittest.TestCase):
    def test_output_has_one_block_per_substation(self):
        model = make_extractor(readout="substation", n_sub=2)
        model.set_graph_mode("round")
        subs = torch.tensor([[0, -1], [0, -1], [1, -1], [1, -1]] * BATCH)
        out, _ = model(**graph_inputs(), node_substations=subs)
        self.assertEqual(out.shape, (BATCH, 2 * 3))


if __name__ == "__main__":
    unittest.main()
