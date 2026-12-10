"""
Unit tests for core/model_benchmark.py.

Tests are organised by class:
  - TestMakeBatches
  - TestCountUniqueTopologies
  - TestTiming
"""
from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn

from core.model_benchmark import count_unique_topologies, make_batches, time_inference, time_train_steps
from grid2op_env.observation_converter import EDGE_INDEX, EDGE_MASK, NODES


def fake_obs(n: int) -> dict[str, np.ndarray]:
    """n graph observations with 3 nodes; even samples use edge (0, 1), odd ones edge (1, 2)."""
    edge_index = np.zeros((n, 2, 2), dtype=np.int32)
    edge_index[0::2, :, 0] = [0, 1]
    edge_index[1::2, :, 0] = [1, 2]
    edge_mask = np.zeros((n, 2), dtype=bool)
    edge_mask[:, 0] = True
    return {NODES: np.random.default_rng(0).normal(size=(n, 3, 4)).astype(np.float32),
            EDGE_INDEX: edge_index, EDGE_MASK: edge_mask}


class TinyModel(nn.Module):
    """Stand-in for a TorchModelV2: linear policy and value heads on the mean node features."""

    def __init__(self, n_actions: int = 5):
        """Linear heads from 4 node features to `n_actions` logits and one value."""
        super().__init__()
        self.policy = nn.Linear(4, n_actions)
        self.value = nn.Linear(4, 1)
        self._features: torch.Tensor | None = None

    def forward(self, input_dict: dict, state: list, seq_lens: None) -> tuple[torch.Tensor, list]:
        """Logits [B, n_actions] from node features [B, N, 4]."""
        self._features = input_dict["obs"][NODES].mean(dim=1)
        return self.policy(self._features), state

    def value_function(self) -> torch.Tensor:
        """Values [B] of the last forward pass."""
        return self.value(self._features).squeeze(-1)


class TestMakeBatches(unittest.TestCase):
    def test_shapes_and_int_cast(self):
        obs, target = fake_obs(10), np.eye(5, dtype=np.float32)[np.arange(10) % 5]
        batches = make_batches(obs, target, batch_size=4, n_batches=5, seed=0)
        self.assertEqual(len(batches), 2)  # capped at 10 // 4
        batch_obs, batch_target = batches[0]
        self.assertEqual(batch_obs[NODES].shape, (4, 3, 4))
        self.assertEqual(batch_obs[EDGE_INDEX].dtype, torch.int64)
        self.assertEqual(batch_target.shape, (4, 5))

    def test_batches_are_disjoint(self):
        obs = fake_obs(8)
        obs[NODES] = np.arange(8, dtype=np.float32)[:, None, None] * np.ones((8, 3, 4), dtype=np.float32)
        batches = make_batches(obs, np.zeros((8, 2), dtype=np.float32), batch_size=4, n_batches=2, seed=1)
        ids = np.concatenate([b[NODES][:, 0, 0].numpy() for b, _ in batches])
        self.assertEqual(sorted(ids.tolist()), list(range(8)))


class TestCountUniqueTopologies(unittest.TestCase):
    def test_counts_masked_edge_sets(self):
        obs = fake_obs(6)
        self.assertEqual(count_unique_topologies(obs), 2)

    def test_ignores_padded_edges(self):
        obs = fake_obs(2)
        obs[EDGE_INDEX][:, :, 0] = [0, 1]
        obs[EDGE_INDEX][1, :, 1] = [2, 0]  # differs only in a masked slot
        self.assertEqual(count_unique_topologies(obs), 1)


class TestTiming(unittest.TestCase):
    def setUp(self):
        obs, target = fake_obs(8), np.eye(5, dtype=np.float32)[np.arange(8) % 5]
        self.batches = make_batches(obs, target, batch_size=4, n_batches=2, seed=0)

    def test_train_steps_update_parameters(self):
        model = TinyModel()
        before = model.policy.weight.detach().clone()
        result = time_train_steps(model, self.batches, torch.device("cpu"), "tiny", "cold")
        self.assertEqual(len(result.ms), 2)
        self.assertEqual(result.batch_size, 4)
        self.assertIsNone(result.cache_entries)
        self.assertFalse(torch.equal(before, model.policy.weight))

    def test_extra_loss_is_called(self):
        calls = []

        def extra(model: nn.Module, obs: dict) -> torch.Tensor:
            calls.append(obs[NODES].shape[0])
            return torch.zeros(())

        time_train_steps(TinyModel(), self.batches, torch.device("cpu"), "tiny", "cold", extra)
        self.assertEqual(calls, [4, 4])

    def test_inference_single_observations(self):
        singles = [b for b, _ in make_batches(fake_obs(3), np.zeros((3, 5), dtype=np.float32), 1, 3, seed=0)]
        result = time_inference(TinyModel(), singles, torch.device("cpu"), "tiny", "warm")
        self.assertEqual((result.mode, result.batch_size, len(result.ms)), ("inference", 1, 3))
        self.assertGreater(result.median_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
