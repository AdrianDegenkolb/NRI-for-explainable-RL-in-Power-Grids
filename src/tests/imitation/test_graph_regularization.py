"""
Unit tests for imitation/graph_regularization.py and the relation-aware Junior in imitation/pretrain.py.

Tests are organised by class:
  - TestConfig
  - TestTauSchedule
  - TestGraphHealth
  - TestRelationAwareJunior (tiny RAPPO model on case14 substation graphs)
"""
from __future__ import annotations

import unittest
import warnings

import grid2op
import numpy as np
import torch
from grid2op.gym_compat import GymEnv
from lightsim2grid import LightSimBackend
from torch import nn

from core.rllib_config import register_custom_models
from grid2op_env.observation_converter import make_observation_converter
from imitation.graph_regularization import (GraphRegularization, graph_health, graph_regularization_from_config,
                                            set_graph_mode, tau_at)
from imitation.pretrain import PretrainConfig, build_policy_model, train
from rarl.prior import PriorBatch
from tests.hydra_config import compose_config
from tests.rarl_rllib.ppo.test_rappo_model import MODEL_CONFIG

warnings.filterwarnings("ignore")


def regularization(anneal_epochs: int = 2) -> GraphRegularization:
    """Settings with tau 1.0 -> 0.2 over `anneal_epochs` epochs."""
    return GraphRegularization(beta_line=0.1, beta_latent=0.1, prob_line_edge=0.9, kappa=0.5, num_edge_types=2,
                               tau_start=1.0, tau_end=0.2, anneal_epochs=anneal_epochs)


class TestConfig(unittest.TestCase):
    def test_reads_rappo36_config(self):
        cfg = compose_config("pretrain_hpo_rappo36", ["imitation.epochs=11", "relation_awareness.sampling.tau_end=0.25"])
        reg = graph_regularization_from_config(cfg)
        self.assertEqual(reg.anneal_epochs, 3)  # ceil(0.2 * 11)
        self.assertEqual((reg.tau_start, reg.tau_end), (1.0, 0.25))

    def test_models_without_encoder_have_none(self):
        self.assertIsNone(graph_regularization_from_config(compose_config("pretrain_hpo_graph36", [])))

    def test_set_graph_mode_ignores_other_models(self):
        set_graph_mode(nn.Linear(2, 2), "round")  # no error


class TestTauSchedule(unittest.TestCase):
    def test_start_end_and_monotone(self):
        reg = regularization(anneal_epochs=2)
        values = [tau_at(step, steps_per_epoch=5, reg=reg) for step in range(12)]
        self.assertAlmostEqual(values[0], 1.0)
        self.assertEqual(values[10:], [0.2, 0.2])
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_no_annealing_gives_final_tau(self):
        self.assertEqual(tau_at(0, 5, regularization(anneal_epochs=0)), 0.2)


class TestGraphHealth(unittest.TestCase):
    def test_density_and_undecided_share(self):
        # One state, 3 pairs: a line pair (q = 0.95), a latent pair (q = 0.5) and a padded pair (ignored).
        q = torch.tensor([[0.95, 0.5, 0.3]])
        posterior = torch.stack([q, 1 - q], dim=-1)
        prior = PriorBatch(prior=posterior, line_mask=torch.tensor([[True, False, False]]),
                           pair_mask=torch.tensor([[True, True, False]]))
        health = graph_health(posterior, prior)
        self.assertAlmostEqual(float(health["density"]), 0.5)
        self.assertAlmostEqual(float(health["undecided_share"]), 0.5)  # 1 of 2 real pairs undecided


class _Samples(torch.utils.data.Dataset):
    """The same converted observation n times with a fixed one-hot target."""

    def __init__(self, obs: dict[str, np.ndarray], n: int, n_actions: int):
        self.obs = {k: torch.as_tensor(v) for k, v in obs.items()}
        self.n, self.target = n, torch.eye(n_actions)[1]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        return {"obs": {k: (v.long() if v.dtype == torch.int64 else v) for k, v in self.obs.items()},
                "target": self.target}


class TestRelationAwareJunior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_custom_models()
        env = grid2op.make("l2rpn_case14_sandbox", backend=LightSimBackend())
        converter = make_observation_converter(
            GymEnv(env), {"observation_space": "SubstationGraphObsSpace", "node_features": "complete",
                          "node_substations": True}, backend=env.backend)
        cls.obs_space = converter.observation_space
        cls.data = _Samples(converter.to_gym(env.reset(seed=0, options={"time serie id": 0})), n=8, n_actions=4)

    def test_history_marks_annealing_epochs_and_logs_graph_terms(self):
        torch.manual_seed(0)
        model = build_policy_model(self.obs_space, 4, MODEL_CONFIG)
        config = PretrainConfig(epochs=3, batch_size=4, patience=5, graph=regularization(anneal_epochs=1))
        _, history = train(model, self.data, self.data, config)
        self.assertEqual([row["selectable"] for row in history], [False, True, True])
        for key in ("train_kl_line", "train_kl_latent", "tau", "val_kl_line", "val_density", "val_undecided_share"):
            self.assertIn(key, history[0])
        self.assertGreater(history[0]["tau"], 0.2)  # still annealing during epoch 1
        self.assertAlmostEqual(history[1]["tau"], 0.2)  # selectable epochs run at the final tau
        self.assertEqual(model.ragnn.graph_mode, "round")  # left in validation mode


if __name__ == "__main__":
    unittest.main()
