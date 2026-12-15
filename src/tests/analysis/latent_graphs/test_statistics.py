"""
Unit tests for the model-free statistics of analysis/latent_graphs: variance.py, agreement.py, bootstrap.py and
the state selection of states.py.

Tests are organised by class:
  - TestSelectStates
  - TestVarianceSplit
  - TestSeedAgreement
  - TestAgreement
  - TestBootstrap
"""
from __future__ import annotations

import unittest

import numpy as np

from analysis.latent_graphs.agreement import (PairAgreement, distance_by_top_agreement, graph_distance,
                                              invalid_choice, js_divergence, junior_vs_senior, pair_agreements, partial_spearman,
                                              pooled_spearman_test, regret, spearman)
from analysis.latent_graphs.bootstrap import chronic_bootstrap, chronic_bootstrap_many, chronic_resamples
from analysis.latent_graphs.states import select_states
from analysis.latent_graphs.variance import (mean_graphs, prepare_variance, seed_agreement, summarize,
                                             variance_split, weighted_split)

S, N, E = 4, 60, 5


class TestSelectStates(unittest.TestCase):
    def test_proportional_and_spread(self):
        chronic = np.array(["a"] * 300 + ["b"] * 100)
        picked = select_states(chronic, 40)
        self.assertEqual((chronic[picked] == "a").sum(), 30)
        self.assertEqual((chronic[picked] == "b").sum(), 10)
        self.assertEqual(picked[0], 0)
        self.assertEqual(picked[29], 299)  # first and last state of chronic a

    def test_small_split_kept_whole(self):
        np.testing.assert_array_equal(select_states(np.array(["a"] * 5), 10), np.arange(5))


class TestVarianceSplit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.seed_effect = rng.normal(size=(S, 1, E))
        self.state_effect = rng.normal(size=(1, N, E))
        self.valid = np.ones((N, E), dtype=bool)

    def test_components_add_up_to_total_variance(self):
        D = self.seed_effect + self.state_effect + np.random.default_rng(1).normal(size=(S, N, E))
        split = variance_split(D, self.valid, min_states=1)
        np.testing.assert_allclose(split.total, D.reshape(-1, E).var(axis=0), rtol=1e-5)

    def test_weights_equal_repeated_states(self):
        rng = np.random.default_rng(2)
        D = self.seed_effect + self.state_effect + rng.normal(size=(S, N, E))
        valid = rng.random((N, E)) < 0.7
        index = rng.integers(N, size=N)
        expected = variance_split(D[:, index], valid[index], min_states=1)
        split, _ = weighted_split(prepare_variance(D, valid, min_states=1), np.bincount(index, minlength=N))
        np.testing.assert_allclose(split.state, expected.state, rtol=1e-4)
        np.testing.assert_allclose(split.interaction, expected.interaction, rtol=1e-4, atol=1e-8)

    def test_pure_seed_effect(self):
        summary = summarize(variance_split(np.broadcast_to(self.seed_effect, (S, N, E)), self.valid, min_states=1))
        self.assertAlmostEqual(summary.seed_share, 1.0, places=5)
        self.assertAlmostEqual(summary.across_states, 0.0, places=5)

    def test_pure_shared_state_effect(self):
        summary = summarize(variance_split(np.broadcast_to(self.state_effect, (S, N, E)), self.valid, min_states=1))
        self.assertAlmostEqual(summary.across_states, 1.0, places=5)
        self.assertAlmostEqual(summary.shared_dynamics, 1.0, places=5)

    def test_invalid_cells_are_ignored_and_rare_pairs_dropped(self):
        D = np.broadcast_to(self.seed_effect, (S, N, E)).copy()
        valid = self.valid.copy()
        valid[: N // 2, 0] = False
        D[:, : N // 2, 0] = np.nan  # e.g. padded pairs
        valid[:, 1] = False
        valid[:3, 1] = True
        split = variance_split(D, valid, min_states=10)
        self.assertTrue(np.isfinite(split.total[0]))
        self.assertTrue(np.isnan(split.total[1]))
        self.assertEqual(summarize(split).n_pairs, E - 1)


class TestSeedAgreement(unittest.TestCase):
    def test_identical_seeds_agree(self):
        D = np.broadcast_to(np.random.default_rng(0).normal(size=(1, N, E)), (S, N, E))
        mean_r, r = seed_agreement(mean_graphs(D, np.ones((N, E), bool)), np.ones(E, bool))
        self.assertAlmostEqual(mean_r, 1.0)
        self.assertEqual(len(r), S * (S - 1) // 2)


class TestAgreement(unittest.TestCase):
    def test_js_divergence(self):
        p = np.array([[1.0, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(js_divergence(p, p), [0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(js_divergence(p[:1], np.array([[0.0, 1.0]]))[0], np.log(2))
        tiny = np.array([[1e-45, 1.0]], dtype=np.float32)  # subnormal: (p + q) / 2 is 0 in float32
        self.assertTrue(np.isfinite(js_divergence(tiny, np.array([[0.0, 1.0]], dtype=np.float32))).all())

    def test_graph_distance_uses_cells_and_weights(self):
        P_s, P_t = np.zeros((1, 3)), np.array([[1.0, 0.5, 0.0]])
        cells = np.array([[True, True, False]])
        self.assertAlmostEqual(graph_distance(P_s, P_t, cells)[0], 0.75)
        self.assertAlmostEqual(graph_distance(P_s, P_t, cells, np.array([[3.0, 1.0, 1.0]]))[0], 3.5 / 4)

    def test_pair_agreements_without_graphs(self):
        policies = [np.eye(3), np.eye(3)[[0, 2, 1]]]
        (pair,) = pair_agreements(policies, None, None)
        np.testing.assert_array_equal(pair.same_top, [True, False, False])
        self.assertTrue(np.isnan(pair.distance).all())

    def test_partial_spearman_removes_confounder(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=2000)
        x, y = z + 0.1 * rng.normal(size=2000), z + 0.1 * rng.normal(size=2000)
        self.assertGreater(spearman(x, y), 0.9)
        self.assertLess(abs(partial_spearman(x, y, z[:, None])), 0.1)

    def test_pooled_test_detects_relation(self):
        rng = np.random.default_rng(0)
        d = rng.random(200)
        pairs = [PairAgreement((0, 1), d, d < 0.5, d + 0.01 * rng.random(200))]
        test = pooled_spearman_test(pairs, n_perm=200)
        self.assertGreater(test.r, 0.9)
        self.assertLess(test.p_value, 0.01)
        same, different = distance_by_top_agreement(pairs)
        self.assertLess(same, different)

    def test_regret(self):
        policy = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
        rho = np.array([[1.0, 0.8], [1.0, 0.8], [np.inf, np.inf]])
        np.testing.assert_allclose(regret(policy, rho)[:2], [0.2, 0.0])
        self.assertTrue(np.isnan(regret(policy, rho)[2]))
        np.testing.assert_array_equal(invalid_choice(policy, rho), [False, False, True])

    def test_junior_vs_senior_identical(self):
        P = np.random.default_rng(0).random((N, E))
        change = junior_vs_senior(P, P, np.ones((N, E), bool))
        self.assertEqual(change.mean_abs_change, 0.0)
        self.assertAlmostEqual(change.mean_graph_r, 1.0)


class TestBootstrap(unittest.TestCase):
    def test_resamples_whole_chronics(self):
        chronic = np.array(["a", "a", "b", "c", "c", "c"])
        for index in chronic_resamples(chronic, 20):
            counts = {name: (chronic[index] == name).sum() for name in "abc"}
            self.assertTrue(counts["a"] % 2 == 0 and counts["c"] % 3 == 0)

    def test_interval_contains_estimate(self):
        rng = np.random.default_rng(0)
        chronic = np.repeat(np.arange(30), 10).astype(str)
        values = rng.normal(size=300)
        ci = chronic_bootstrap(lambda i: float(values[i].mean()), chronic, n_boot=200)
        self.assertLessEqual(ci.low, ci.estimate)
        self.assertLessEqual(ci.estimate, ci.high)
        many = chronic_bootstrap_many(lambda i: {"mean": float(values[i].mean())}, chronic, n_boot=200)
        self.assertAlmostEqual(many["mean"].estimate, ci.estimate)
        self.assertAlmostEqual(many["mean"].low, ci.low)  # same seed, same resamples


if __name__ == "__main__":
    unittest.main()
