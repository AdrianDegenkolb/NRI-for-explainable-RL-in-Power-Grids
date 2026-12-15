"""
Unit tests for rarl_rllib/ppo/rappo_model.py (RAActorCriticModel) on the padded substation graph of the
graph comparison: per-substation readout, node mask, graph modes and the per-state prior of the PPO loss.
"""
from __future__ import annotations

import unittest
import warnings
from types import SimpleNamespace

import grid2op
import numpy as np
import torch
from grid2op.gym_compat import GymEnv
from lightsim2grid import LightSimBackend

from core.rllib_config import register_custom_models
from grid2op_env.observation_converter import NODE_MASK, make_observation_converter
from imitation.pretrain import build_policy_model, policy_logits
from rarl_rllib.common import build_prior_batch

warnings.filterwarnings("ignore")
N_ACTIONS = 4
OUT_DIM = 3
MODEL_CONFIG = {
    "custom_model": "ra_actor_critic_model",
    "fcnet_hiddens": [16],
    "fcnet_activation": "relu",
    "post_fcnet_hiddens": [],
    "custom_model_config": {
        "encoder": {"max_degree": 20, "max_path_distance": 50, "hidden_dim": 8, "num_layers": 2,
                    "num_attention_heads": 2},
        "gnn": {"hidden_dim": 8, "out_dim": OUT_DIM, "num_layers": 2, "readout": "substation"},
        "sampling": {"tau": 0.5},
        "latent_space": {"num_edge_types": 2},
        "sparsification": {"top_k_multiplier": 0},
    },
}


class TestRAPPOModelSubstationGraph(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        register_custom_models()
        cls.env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
        config = {"observation_space": "SubstationGraphObsSpace", "node_features": "complete",
                  "node_substations": True}
        cls.converter = make_observation_converter(GymEnv(cls.env), config, backend=cls.env.backend)
        obs = cls.env.reset(seed=0, options={"time serie id": 0})
        g = cls.converter.to_gym(obs)
        cls.batch = {key: torch.as_tensor(np.stack([value] * 2)) for key, value in g.items()}

    def setUp(self):
        torch.manual_seed(0)
        self.model = build_policy_model(self.converter.observation_space, N_ACTIONS, MODEL_CONFIG).eval()

    def test_observation_is_padded(self):
        self.assertFalse(self.batch[NODE_MASK].all(), "substation graph should have unused busbar slots")

    def test_head_input_is_substations_times_out_dim(self):
        first_hidden = self.model.mlp._hidden_layers[0]._model[0]
        self.assertEqual(first_hidden.in_features, self.env.n_sub * OUT_DIM)

    def test_logits_values_and_pair_mask(self):
        self.model.set_graph_mode("round")
        logits = policy_logits(self.model, self.batch)
        self.assertEqual(logits.shape, (2, N_ACTIONS))
        self.assertEqual(self.model.value_function().shape, (2,))
        self.assertFalse(torch.isnan(logits).any())
        n_real = int(self.batch[NODE_MASK][0].sum())
        self.assertEqual(int(self.model.get_pair_mask()[0].sum()), n_real * (n_real - 1))

    def test_round_mode_is_deterministic(self):
        self.model.set_graph_mode("round")
        torch.testing.assert_close(policy_logits(self.model, self.batch), policy_logits(self.model, self.batch))

    def test_prior_matches_posterior_layout(self):
        policy = SimpleNamespace(observation_space=self.converter.observation_space, prior_prob_for_graph_edge=0.9,
                                 temperature=0.5, num_edge_types=2)
        prior = build_prior_batch(policy, self.batch)
        policy_logits(self.model, self.batch)
        self.assertEqual(prior.prior.shape, self.model.get_posterior().shape)
        torch.testing.assert_close(prior.pair_mask, self.model.get_pair_mask())


if __name__ == "__main__":
    unittest.main()
