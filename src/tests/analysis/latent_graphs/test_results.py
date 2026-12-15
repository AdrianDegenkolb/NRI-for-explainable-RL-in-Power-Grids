"""
Unit tests for analysis/latent_graphs/results.py and the model discovery of pipeline.py, on synthetic outputs.

Tests are organised by class:
  - TestDiscovery
  - TestTables
  - TestFigureData
  - TestAblationSurvival
  - TestPerformanceAndHPO
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from analysis.episodes import make_episodes, save_episodes
from analysis.latent_graphs import results
from analysis.latent_graphs.integrated_gradients import BASELINES, IGResult
from analysis.latent_graphs.graph_ablation import ABLATIONS
from analysis.latent_graphs.pipeline import AnalysisPaths, ModelRun, discover_models
from analysis.latent_graphs.recording import GraphRecord
from analysis.latent_graphs.states import StateSet
from grid2op_env.observation_converter import NODES

N_NODES, N_STATES, N_ACTIONS, SEEDS = 4, 40, 3, (0, 1, 2)
E = N_NODES * (N_NODES - 1)


def synthetic_states(rng: np.random.Generator) -> StateSet:
    """States of 4 real nodes; pairs 0-2 are line pairs."""
    line = np.zeros((N_STATES, E), bool)
    line[:, :3] = True
    return StateSet(obs={NODES: np.zeros((N_STATES, N_NODES, 2), np.float32)},
                    chronic=np.repeat(np.arange(8), 5).astype(str), step=np.arange(N_STATES),
                    dataset_index=np.arange(N_STATES), tutor_action=rng.integers(N_ACTIONS, size=N_STATES),
                    max_rho=rng.random((N_STATES, N_ACTIONS)), tutor_entropy=rng.random(N_STATES),
                    topology_distance=rng.integers(5, size=N_STATES), prior=np.full((N_STATES, E), 0.2, np.float32),
                    line_mask=line, pair_mask=np.ones((N_STATES, E), bool))


def write_outputs(paths: AnalysisPaths, rng: np.random.Generator) -> None:
    """Records of every model kind, IG and ablation files of Juniors and Seniors (val split)."""
    for kind in ("junior", "senior", "untrained", "gnn"):
        for seed in SEEDS:
            model = ModelRun(kind, seed, Path())
            probs = None if kind == "gnn" else rng.random((N_STATES, E)).astype(np.float32)
            policy = rng.dirichlet(np.ones(N_ACTIONS), size=N_STATES)
            GraphRecord(policy=policy, edge_probs=probs).save(paths.record(model, "val"))
            if kind in ("junior", "senior"):
                for baseline in BASELINES:
                    paths.ig(model, "val", baseline).parent.mkdir(parents=True, exist_ok=True)
                    IGResult(rng.normal(size=(N_STATES, E)).astype(np.float32), rng.normal(size=N_STATES),
                             np.zeros(N_STATES)).save(paths.ig(model, "val", baseline))
                for ablation in ABLATIONS:
                    paths.ablation(model, "val", ablation).parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(paths.ablation(model, "val", ablation), policy=policy[::-1])


class TestDiscovery(unittest.TestCase):
    def test_finds_trained_runs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in ("junior_s0", "junior_s1", "eval/senior_s0", "junior_s2_tmp", "eval/senior_s1"):
                (root / run).mkdir(parents=True)
                if run != "eval/senior_s1":  # no weights: unfinished
                    (root / run / "policy_weights.pt").touch()
            names = [m.name for m in discover_models(root)]
            self.assertEqual(names, ["junior_s0", "junior_s1", "senior_s0", "untrained_s0", "untrained_s1"])


class SyntheticOutputs(unittest.TestCase):
    """Writes the synthetic analysis outputs once per test class."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.paths = AnalysisPaths(Path(cls.tmp.name))
        cls.states = synthetic_states(rng)
        write_outputs(cls.paths, rng)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestTables(SyntheticOutputs):
    def test_seeds_of(self):
        self.assertEqual(results.seeds_of(self.paths, "senior", "val"), list(SEEDS))

    def test_variance_table(self):
        table = results.variance_table(self.paths, self.states, "val", n_boot=5)
        self.assertEqual(len(table), 3 * 2)
        self.assertTrue(((table.across_states >= 0) & (table.across_states <= 1)).all())

    def test_agreement_tables(self):
        table = results.agreement_table(self.paths, self.states, "val", n_perm=10)
        self.assertEqual(set(table.variant), {"plain", "controlled", "ig_weighted"})
        actions = results.action_agreement_table(self.paths, self.states, "val")
        self.assertIn("gnn", set(actions.model))
        self.assertTrue((actions.invalid_choice == 0).all())

    def test_ig_ablation_and_junior_senior_tables(self):
        self.assertEqual(len(results.ig_table(self.paths, "val")), 2 * len(SEEDS) * len(BASELINES))
        ablation = results.ablation_policy_table(self.paths, "val")
        self.assertEqual(len(ablation), 2 * len(SEEDS) * len(ABLATIONS))
        self.assertEqual(len(results.junior_senior_table(self.paths, self.states, "val")), len(SEEDS))
        top = results.top_edges(IGResult.load(self.paths.ig(ModelRun("senior", 0, Path()), "val", "prior")),
                                self.states, k=4)
        self.assertEqual(len(top), 4)
        self.assertTrue(top.mean_abs_attribution.is_monotonic_decreasing)

    def test_health_table(self):
        table = results.health_table(self.paths, self.states, "val")
        self.assertIsInstance(table, pd.DataFrame)
        self.assertEqual(len(table), 3 * len(SEEDS))


class TestFigureData(SyntheticOutputs):
    """Per-seed data of the key-result figures (reuses the synthetic outputs of TestTables)."""

    def test_seed_correlations_match_variance_table(self):
        pairs = results.seed_correlations(self.paths, self.states, "val", "senior")
        self.assertEqual(len(pairs), 3)
        table = results.variance_table(self.paths, self.states, "val", n_boot=2)
        row = table[(table.model == "senior") & (table.edge_type == "latent")].iloc[0]
        self.assertAlmostEqual(pairs.r.mean(), row.seed_r, places=5)
        means = results.seed_mean_graphs(self.paths, self.states, "val", "senior")
        self.assertEqual(list(means.columns), [f"seed {s}" for s in SEEDS])
        self.assertAlmostEqual(np.corrcoef(means["seed 0"], means["seed 1"])[0, 1], pairs.r.iloc[0], places=5)

    def test_seed_logprob_difference(self):
        records = results.load_records(self.paths, "senior", "val")
        logp = [np.log(r.policy[np.arange(N_STATES), self.states.tutor_action]) for r in records.values()]
        expected = np.mean([np.abs(logp[0] - logp[1]).mean(), np.abs(logp[0] - logp[2]).mean(),
                            np.abs(logp[1] - logp[2]).mean()])
        self.assertAlmostEqual(results.seed_logprob_difference(self.paths, self.states, "val", "senior"), expected)

    def test_seed_pair_frame(self):
        frame = results.seed_pair_frame(self.paths, self.states, "val", "senior")
        self.assertEqual(len(frame), 3 * N_STATES)
        self.assertTrue(frame.distance.notna().all())
        gnn = results.seed_pair_frame(self.paths, self.states, "val", "gnn")
        self.assertTrue(gnn.distance.isna().all())
        same, _ = results.action_agreement(results.pair_agreements(
            [r.policy for r in results.load_records(self.paths, "gnn", "val").values()], None, None))
        self.assertAlmostEqual(gnn.same_top.mean(), same)

    def test_mean_graph_frame_and_edge_probs(self):
        frame = results.mean_graph_frame(self.paths, self.states, "val")
        self.assertEqual(len(frame), len(SEEDS) * (E - 3))
        self.assertTrue(frame[["junior", "senior"]].apply(lambda c: c.between(0, 1)).all().all())
        probs = results.latent_edge_probs(self.paths, self.states, "val", "junior")
        self.assertEqual(len(probs), len(SEEDS) * self.states.latent_mask.sum())

    def test_hpo_trials(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study()
        study.optimize(lambda t: t.suggest_float("a.b.beta", 1e-4, 1, log=True), n_trials=3)
        frame = results.hpo_trials(study)
        self.assertEqual(list(frame.columns), ["number", "value", "beta"])
        self.assertEqual(len(frame), 3)


class TestAblationSurvival(unittest.TestCase):
    def test_claim_and_jobs_entries_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            for seed in (0, 1):
                for folder, steps in (("rollout", 10), ("rollout_ablation_prior", 5)):
                    (eval_dir / f"senior_s{seed}" / folder).mkdir(parents=True)
                    save_episodes(make_episodes([{"agent": "x", "chronic": "a", "steps_survived": steps, "max_step": 10}]),
                                  eval_dir / f"senior_s{seed}" / folder / "episodes_testenv_000.csv")
                (eval_dir / f"senior_s{seed}.claim").mkdir()
                (eval_dir / f"senior_s{seed}.jobs").write_text("1")
            per_seed = results.ablation_survival_per_seed(Path(tmp))
            self.assertEqual(sorted(per_seed.seed), [0, 1])
            self.assertTrue((per_seed.delta == -50.0).all())
            table = results.ablation_survival_table(Path(tmp))
            self.assertEqual(table.ablation.tolist(), ["prior"])
            self.assertEqual(table.delta_pp.iloc[0], -50.0)
            self.assertEqual(table.effect.iloc[0], "negative")


class TestPerformanceAndHPO(unittest.TestCase):
    def test_classify_performance(self):
        self.assertEqual(results.classify_performance(81.0, 76.0), "better")
        self.assertEqual(results.classify_performance(71.0, 76.0), "worse")
        self.assertEqual(results.classify_performance(74.0, 76.0), "on par")

    def test_best_trials_flags_lower_bound(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study()
        line, latent = results.BETA_PARAMS
        for beta in (2e-4, 0.5, 1e-3):
            study.enqueue_trial({line: beta, latent: 0.1})
        study.optimize(lambda t: t.suggest_float(line, 1e-4, 1, log=True) + 0 * t.suggest_float(latent, 1e-4, 1, log=True),
                       n_trials=3)
        table = results.best_trials(study, k=2)
        self.assertEqual(table.number.tolist(), [0, 2])
        self.assertEqual(table[f"{line}_near_lower_bound"].tolist(), [True, False])
        self.assertEqual(len(results.hpo_importances(study)), 2)

    def test_survival_table_skips_agents_without_rollouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "s0"
            folder.mkdir()
            episodes = make_episodes([{"agent": "x", "chronic": "a", "steps_survived": 10, "max_step": 10}])
            save_episodes(episodes, folder / "episodes_testenv_000.csv")
            table = results.survival_table({"rappo": {0: folder}, "missing": {0: Path(tmp) / "none"}}, "testenv")
            self.assertEqual(list(table.index), ["rappo"])
            self.assertEqual(table.loc["rappo", "steps_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
