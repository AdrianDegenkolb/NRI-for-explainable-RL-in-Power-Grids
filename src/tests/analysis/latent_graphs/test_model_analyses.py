"""
Unit tests for the model-based analyses of analysis/latent_graphs (recording.py, graph_ablation.py,
integrated_gradients.py) and the graph transform of rarl/nn/feature_extractor.py, with a tiny RAPPO model on
case14 substation graphs.

Tests are organised by class:
  - TestRecording
  - TestGraphAblation
  - TestIntegratedGradients
"""
from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

import grid2op
import numpy as np
import torch
from grid2op.gym_compat import GymEnv
from lightsim2grid import LightSimBackend

from analysis.latent_graphs.graph_ablation import (ablated_policies, ablation_chooser, mean_graph, policy_change,
                                                   shuffle_latent)
from analysis.latent_graphs.integrated_gradients import integrated_gradients
from analysis.latent_graphs.recording import GraphRecord, record, record_graph_health, rounded_vs_sampled_agreement
from analysis.latent_graphs.states import PriorSettings, StateSet, compute_prior
from core.rllib_config import register_custom_models
from grid2op_env.observation_converter import make_observation_converter
from imitation.pretrain import build_policy_model
from tests.rarl_rllib.ppo.test_rappo_model import MODEL_CONFIG

warnings.filterwarnings("ignore")
N_ACTIONS = 4
N_STATES = 6
PRIOR = PriorSettings(prob_line_edge=0.9, kappa=0.5)
DEVICE = torch.device("cpu")


def make_states(converter, env) -> StateSet:
    """A state set of the first steps of chronic 0 (fake Tutor data)."""
    obs = env.reset(seed=0, options={"time serie id": 0})
    rows = []
    for _ in range(N_STATES):
        rows.append(converter.to_gym(obs))
        obs, *_ = env.step(env.action_space({}))
    arrays = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
    prior, line_mask, pair_mask = compute_prior(arrays, PRIOR)
    n = N_STATES
    return StateSet(obs=arrays, chronic=np.array(["a", "a", "a", "b", "b", "b"]), step=np.arange(n),
                    dataset_index=np.arange(n), tutor_action=np.arange(n) % N_ACTIONS,
                    max_rho=np.random.default_rng(0).random((n, N_ACTIONS)), tutor_entropy=np.zeros(n),
                    topology_distance=np.zeros(n, int), prior=prior, line_mask=line_mask, pair_mask=pair_mask)


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_custom_models()
        cls.env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
        cls.converter = make_observation_converter(
            GymEnv(cls.env), {"observation_space": "SubstationGraphObsSpace", "node_features": "complete",
                              "node_substations": True}, backend=cls.env.backend)
        cls.states = make_states(cls.converter, cls.env)

    def setUp(self):
        torch.manual_seed(0)
        self.model = build_policy_model(self.converter.observation_space, N_ACTIONS, MODEL_CONFIG)
        self.model.eval()
        self.model.set_graph_mode("round")


class TestRecording(_Base):
    def test_record_shapes_and_roundtrip(self):
        rec = record(self.model, self.states, DEVICE, batch_size=4, n_samples=3)
        self.assertEqual(rec.policy.shape, (N_STATES, N_ACTIONS))
        self.assertEqual(rec.edge_probs.shape, self.states.prior.shape)
        self.assertEqual(rec.sampled_top.shape, (N_STATES,))
        self.assertTrue(0.0 <= rounded_vs_sampled_agreement(rec) <= 1.0)
        self.assertEqual(set(record_graph_health(rec, self.states)), {"density", "undecided_share"})
        with tempfile.TemporaryDirectory() as tmp:
            rec.save(Path(tmp) / "r.npz")
            np.testing.assert_array_equal(GraphRecord.load(Path(tmp) / "r.npz").edge_probs, rec.edge_probs)
            self.states.save(Path(tmp) / "s.npz")
            loaded = StateSet.load(Path(tmp) / "s.npz")
            for key, value in self.states.obs.items():
                np.testing.assert_array_equal(loaded.obs[key], value)
            np.testing.assert_array_equal(loaded.prior, self.states.prior)
            self.assertEqual(len(loaded), N_STATES)

    def test_prior_matches_model_pairs(self):
        self.model(  # pair mask of a forward pass equals the state set's
            {"obs": self.states.torch_obs(np.arange(N_STATES))}, [], None)
        np.testing.assert_array_equal(self.model.get_pair_mask().numpy(), self.states.pair_mask)


class TestGraphAblation(_Base):
    def test_identity_transform_keeps_policy(self):
        original = record(self.model, self.states, DEVICE, n_samples=0).policy
        self.model.set_graph_transform(lambda posterior, pair_mask: posterior)
        same = record(self.model, self.states, DEVICE, n_samples=0).policy
        self.model.set_graph_transform(None)
        np.testing.assert_allclose(same, original, atol=1e-6)

    def test_ablations_run_and_reset_transform(self):
        rec = record(self.model, self.states, DEVICE, n_samples=0)
        mean_q = mean_graph(rec.edge_probs, self.states.pair_mask)
        for kind in ("mean", "prior", "shuffle"):
            ablated = ablated_policies(self.model, self.states, kind, DEVICE, mean_q=mean_q)
            self.assertEqual(ablated.shape, rec.policy.shape)
            change = policy_change(rec.policy, ablated)
            self.assertGreaterEqual(change.js, 0.0)
            self.assertIsNone(self.model.ragnn.graph_transform)

    def test_shuffle_keeps_line_cells_and_values(self):
        q = torch.rand(2, 6)
        latent = torch.tensor([[True, True, True, False, False, False]] * 2)
        out = shuffle_latent(q, latent, torch.Generator().manual_seed(0))
        torch.testing.assert_close(out[:, 3:], q[:, 3:])
        torch.testing.assert_close(out[:, :3].sort(dim=1).values, q[:, :3].sort(dim=1).values)

    def test_rollout_chooser(self):
        gym_obs = self.converter.to_gym(self.env.reset(seed=0, options={"time serie id": 0}))
        action = ablation_chooser(self.model, DEVICE, "prior", PRIOR)(None, gym_obs)
        self.assertIn(action, range(N_ACTIONS))


class TestIntegratedGradients(_Base):
    def test_completeness(self):
        for kind in ("prior", "empty"):
            result = integrated_gradients(self.model, self.states, kind, DEVICE, steps=64, batch_size=4)
            self.assertEqual(result.attributions.shape, self.states.prior.shape)
            self.assertTrue((result.attributions[~self.states.pair_mask] == 0).all())
            scale = np.abs(result.total_effect).max() + 1e-6
            self.assertLess(result.completeness_error.max() / scale, 0.05, kind)
        self.assertEqual(self.model.ragnn.graph_mode, "round")
        self.assertIsNone(self.model.ragnn.graph_transform)


if __name__ == "__main__":
    unittest.main()
