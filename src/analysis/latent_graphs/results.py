"""
Result tables of the latent-graph analysis ("RAPPO on 36 Final"), from the outputs of `analysis.latent_graphs.pipeline`
and the rollouts, for experiments/rappo36_results.ipynb. One function per table of the note:

    health_table            graph health and rounded vs sampled (section 1)
    variance_table          variance split and seed agreement with chronic-bootstrap CIs (3.1, 3.2)
    agreement_table         graph distance vs action agreement, controls, IG weighting (3.3)
    action_agreement_table  action agreement and regret of every model kind, incl. GNN Seniors (3.3)
    junior_senior_table     how RL changed the graphs (3.4)
    ig_table, top_edges     integrated gradients: total effects, completeness, top pairs (4.1)
    ablation_policy_table   policy change under graph ablations on the state sets (4.2)
    ablation_survival_table survival change under graph ablations in test rollouts (4.2)
    survival_table, classify_performance   RQ1: survival over seeds vs the GNN Seniors
    hpo_importances, best_trials           HPO checks: fANOVA importance, betas of the best trials

Per-seed data of the key-result figures (`analysis.latent_graphs.figures`): seed_correlations, seed_pair_frame,
seed_mean_graphs, seed_logprob_difference, mean_graph_frame, latent_edge_probs, ablation_survival_per_seed, hpo_trials.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import optuna

from analysis.episodes import survival_over_seeds, survival_per_seed
from analysis.latent_graphs.agreement import (action_agreement, distance_by_top_agreement, invalid_choice,
                                              junior_vs_senior, pair_agreements, pooled_spearman_test, regret)
from analysis.latent_graphs.bootstrap import chronic_bootstrap_many
from analysis.latent_graphs.graph_ablation import ABLATIONS, classify_effect, policy_change
from analysis.latent_graphs.integrated_gradients import BASELINES, IGResult
from analysis.latent_graphs.pipeline import AnalysisPaths, ModelRun
from analysis.latent_graphs.recording import GraphRecord, record_graph_health, rounded_vs_sampled_agreement
from analysis.latent_graphs.states import StateSet
from analysis.latent_graphs.variance import (MIN_STATES, VarianceInputs, deviation_from_prior, kept_pairs,
                                             mean_graphs, pearson, prepare_variance, seed_agreement, summarize,
                                             weighted_split)
from grid2op_env.observation_converter import NODE_SUBSTATIONS, NODES
from rarl.graph import fully_connected_edge_index

GRAPH_KINDS = ("junior", "senior", "untrained")
EDGE_TYPES = ("line", "latent")
PERFORMANCE_THRESHOLD_PP = 5.0  # RQ1: better / worse than the reference by at least this many percentage points
BETA_PARAMS = ("relation_awareness.loss.beta_graph_edges", "relation_awareness.loss.beta_non_graph_edges")


def seeds_of(paths: AnalysisPaths, kind: str, split: str) -> list[int]:
    """Seeds with a record of model kind `kind` on `split`."""
    return sorted(int(p.name[len(kind) + 2:].split("_")[0]) for p in (paths.root / "records").glob(f"{kind}_s*_{split}.npz"))


def load_records(paths: AnalysisPaths, kind: str, split: str) -> dict[int, GraphRecord]:
    """Records of all seeds of a model kind, by seed."""
    return {s: GraphRecord.load(paths.record(ModelRun(kind, s, Path()), split)) for s in seeds_of(paths, kind, split)}


def edge_cells(states: StateSet, edge_type: str) -> np.ndarray:
    """Cells [n, E] of an edge type: line pairs or latent pairs of real nodes."""
    return states.line_mask & states.pair_mask if edge_type == "line" else states.latent_mask


def health_table(paths: AnalysisPaths, states: StateSet, split: str) -> pd.DataFrame:
    """Density, undecided share and rounded-vs-sampled agreement of every relation-aware model."""
    rows = []
    for kind in GRAPH_KINDS:
        for seed, rec in load_records(paths, kind, split).items():
            row = {"model": kind, "seed": seed, **record_graph_health(rec, states)}
            if rec.sampled_top is not None:
                row["rounded_vs_sampled"] = rounded_vs_sampled_agreement(rec)
            rows.append(row)
    return pd.DataFrame(rows)


def variance_stats(inputs: VarianceInputs, index: np.ndarray) -> dict[str, float]:
    """Variance shares and seed agreement on the states `index` (indices may repeat: used as state weights)."""
    weights = np.bincount(index, minlength=inputs.valid.shape[0])
    split, seed_means = weighted_split(inputs, weights)
    stats = asdict(summarize(split))
    stats["seed_r"] = seed_agreement(seed_means, np.ones(seed_means.shape[1], dtype=bool))[0]
    return stats


def variance_table(paths: AnalysisPaths, states: StateSet, split: str, n_boot: int = 200) -> pd.DataFrame:
    """Variance split and seed agreement per model kind and edge type, with chronic-bootstrap 95 % CIs.

    Columns: model, edge_type, and for each statistic (across_states, shared_dynamics, seed_share, seed_r, n_pairs)
    its estimate and `<stat>_low`/`<stat>_high`.
    """
    rows = []
    for kind in GRAPH_KINDS:
        records = load_records(paths, kind, split)
        if len(records) < 2:
            continue
        D = deviation_from_prior([r.edge_probs for r in records.values()], states.prior)
        for edge_type in EDGE_TYPES:
            inputs = prepare_variance(D, edge_cells(states, edge_type), MIN_STATES)
            cis = chronic_bootstrap_many(lambda i: variance_stats(inputs, i), states.chronic, n_boot)
            row = {"model": kind, "edge_type": edge_type}
            for stat, ci in cis.items():
                row[stat], row[f"{stat}_low"], row[f"{stat}_high"] = ci.estimate, ci.low, ci.high
            rows.append(row)
    return pd.DataFrame(rows)


def covariates(states: StateSet) -> np.ndarray:
    """Per-state covariates of the agreement controls [n, 3]: max rho of do-nothing, Tutor entropy, topology distance."""
    return np.column_stack([states.rho_do_nothing, states.tutor_entropy, states.topology_distance.astype(float)])


def ig_weights(paths: AnalysisPaths, kind: str, split: str, baseline: str, seeds: list[int]) -> list[np.ndarray] | None:
    """|IG| per cell [n, E] of every seed, or None if an IG file is missing."""
    files = [paths.ig(ModelRun(kind, s, Path()), split, baseline) for s in seeds]
    if not all(f.exists() for f in files):
        return None
    return [np.abs(IGResult.load(f).attributions) for f in files]


def agreement_table(paths: AnalysisPaths, states: StateSet, split: str, ig_baseline: str = "prior",
                    n_perm: int = 1000) -> pd.DataFrame:
    """Graph distance vs action agreement per model kind (latent pairs), plain, controlled and IG-weighted.

    Columns: model, variant ("plain", "controlled", "ig_weighted"), r (Spearman of graph distance and JS divergence,
    pooled over seed pairs), null_mean, p_value, distance_same_top, distance_different_top.
    """
    rows = []
    for kind in GRAPH_KINDS:
        records = load_records(paths, kind, split)
        if len(records) < 2:
            continue
        seeds = list(records)
        policies, probs = [r.policy for r in records.values()], [r.edge_probs for r in records.values()]
        variants = {"plain": (None, None), "controlled": (None, covariates(states))}
        weights = ig_weights(paths, kind, split, ig_baseline, seeds) if kind != "untrained" else None
        if weights is not None:
            variants["ig_weighted"] = (weights, None)
        for variant, (w, cov) in variants.items():
            pairs = pair_agreements(policies, probs, states.latent_mask, w)
            test = pooled_spearman_test(pairs, n_perm, covariates=cov)
            same, different = distance_by_top_agreement(pairs)
            rows.append({"model": kind, "variant": variant, **asdict(test),
                         "distance_same_top": same, "distance_different_top": different})
    return pd.DataFrame(rows)


def action_agreement_table(paths: AnalysisPaths, states: StateSet, split: str) -> pd.DataFrame:
    """Same-top-action share and JS divergence between seeds, mean regret (valid top actions only) and share of
    invalid top actions, per model kind (incl. GNN)."""
    rows = []
    for kind in (*GRAPH_KINDS, "gnn"):
        records = load_records(paths, kind, split)
        if not records:
            continue
        policies = [r.policy for r in records.values()]
        same, js = action_agreement(pair_agreements(policies, None, None)) if len(policies) > 1 else (np.nan, np.nan)
        regrets = [np.nanmean(regret(p, states.max_rho)) for p in policies]
        rows.append({"model": kind, "seeds": len(policies), "same_top": same, "js": js,
                     "regret_mean": float(np.mean(regrets)),
                     "regret_sd": float(np.std(regrets, ddof=1)) if len(regrets) > 1 else np.nan,
                     "invalid_choice": float(np.mean([invalid_choice(p, states.max_rho).mean() for p in policies]))})
    return pd.DataFrame(rows)


def junior_senior_table(paths: AnalysisPaths, states: StateSet, split: str) -> pd.DataFrame:
    """Per seed: mean |P_Senior - P_Junior| and Pearson r of the mean graphs, on latent pairs."""
    juniors, seniors = load_records(paths, "junior", split), load_records(paths, "senior", split)
    rows = [{"seed": s, **asdict(junior_vs_senior(juniors[s].edge_probs, seniors[s].edge_probs, states.latent_mask))}
            for s in sorted(set(juniors) & set(seniors))]
    return pd.DataFrame(rows)


def ig_table(paths: AnalysisPaths, split: str) -> pd.DataFrame:
    """Per model and baseline: mean total effect, mean |total effect| and completeness error relative to it."""
    rows = []
    for kind in ("junior", "senior"):
        for seed in seeds_of(paths, kind, split):
            for baseline in BASELINES:
                path = paths.ig(ModelRun(kind, seed, Path()), split, baseline)
                if path.exists():
                    ig = IGResult.load(path)
                    scale = np.abs(ig.total_effect).mean()
                    rows.append({"model": kind, "seed": seed, "baseline": baseline,
                                 "effect": float(ig.total_effect.mean()), "abs_effect": float(scale),
                                 "completeness_rel": float(ig.completeness_error.mean() / scale) if scale > 0 else np.nan})
    return pd.DataFrame(rows)


def pair_endpoints(states: StateSet) -> np.ndarray:
    """Node slots (i, j) of every pair [E, 2], in the model's pair order."""
    return fully_connected_edge_index(states.obs[NODES].shape[1]).T.numpy()


def slot_substations(states: StateSet) -> np.ndarray | None:
    """Substation of every node slot [N] (the first state's; -1 = none), if the observation has it."""
    if NODE_SUBSTATIONS not in states.obs:
        return None
    return states.obs[NODE_SUBSTATIONS][0][:, 0]


def top_edges(ig: IGResult, states: StateSet, k: int = 10, action: int | None = None) -> pd.DataFrame:
    """Pairs with the largest mean |attribution| (optionally only in states where the Tutor took `action`).

    Columns: pair, slot_i, slot_j, sub_i, sub_j (if known), line_share (share of the states where the pair was a
    line pair), mean_abs_attribution, mean_attribution.
    """
    rows = np.flatnonzero(states.tutor_action == action) if action is not None else np.arange(len(states))
    attr = ig.attributions[rows]
    real = states.pair_mask[rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_abs = np.abs(attr).sum(0) / real.sum(0)
        mean = attr.sum(0) / real.sum(0)
        line_share = (states.line_mask[rows] & real).sum(0) / real.sum(0)
    top = np.argsort(np.nan_to_num(mean_abs, nan=-1))[::-1][:k]
    ends = pair_endpoints(states)[top]
    table = pd.DataFrame({"pair": top, "slot_i": ends[:, 0], "slot_j": ends[:, 1], "line_share": line_share[top],
                          "mean_abs_attribution": mean_abs[top], "mean_attribution": mean[top]})
    subs = slot_substations(states)
    if subs is not None:
        table.insert(3, "sub_i", subs[ends[:, 0]])
        table.insert(4, "sub_j", subs[ends[:, 1]])
    return table


def ablation_policy_table(paths: AnalysisPaths, split: str) -> pd.DataFrame:
    """Per model and ablation: JS divergence to the original policy and share of changed top actions."""
    rows = []
    for kind in ("junior", "senior"):
        for seed, rec in load_records(paths, kind, split).items():
            for ablation in ABLATIONS:
                path = paths.ablation(ModelRun(kind, seed, Path()), split, ablation)
                if path.exists():
                    with np.load(path) as data:
                        change = policy_change(rec.policy, data["policy"])
                    rows.append({"model": kind, "seed": seed, "ablation": ablation, **asdict(change)})
    return pd.DataFrame(rows)


def ablation_survival_per_seed(experiment_dir: Path) -> pd.DataFrame:
    """Test step survival of every Senior with and without each graph ablation.

    Args:
        experiment_dir: results/senior/<experiment>/substation.

    Returns:
        One row per seed and ablation with both rollouts: seed, ablation, original and ablated mean step survival
        (%), delta (pp).
    """
    seniors = seed_dirs(Path(experiment_dir) / "eval", "senior_s")  # skips senior_s<seed>.claim / .jobs
    original = survival_per_seed({s: p / "rollout" for s, p in seniors.items()}, "testenv")["mean_survival_pct"]
    frames = []
    for ablation in ABLATIONS:
        ablated = survival_per_seed({s: p / f"rollout_ablation_{ablation}" for s, p in seniors.items()},
                                    "testenv")["mean_survival_pct"]
        both = pd.DataFrame({"original": original, "ablated": ablated}).dropna()
        if not both.empty:
            frames.append(both.assign(ablation=ablation, delta=both.ablated - both.original).rename_axis("seed"))
    columns = ["seed", "ablation", "original", "ablated", "delta"]
    return pd.concat(frames).reset_index()[columns] if frames else pd.DataFrame(columns=columns)


def ablation_survival_table(experiment_dir: Path) -> pd.DataFrame:
    """Test step survival of every Senior with and without each graph ablation, and the classified effect.

    Args:
        experiment_dir: results/senior/<experiment>/substation.

    Returns:
        One row per ablation: seeds, original and ablated mean step survival (%), delta (pp, mean over seeds of the
        paired difference), sd of the delta, effect ("positive", "negative", "neutral").
    """
    rows = []
    for ablation, group in ablation_survival_per_seed(experiment_dir).groupby("ablation", sort=False):
        delta = group.delta
        rows.append({"ablation": ablation, "seeds": len(delta), "original": group.original.mean(),
                     "ablated": group.ablated.mean(), "delta_pp": delta.mean(),
                     "delta_sd": delta.std(ddof=1) if len(delta) > 1 else np.nan,
                     "effect": classify_effect(delta.mean())})
    return pd.DataFrame(rows)


def rollout_folders(run_dirs: dict[int, Path]) -> dict[int, Path]:
    """Rollout folder (`<run dir>/rollout`) of every seed."""
    return {seed: run_dir / "rollout" for seed, run_dir in run_dirs.items()}


def seed_dirs(directory: Path, prefix: str) -> dict[int, Path]:
    """Directories `<prefix><seed>` in `directory`, by seed."""
    return {int(p.name[len(prefix):]): p for p in sorted(Path(directory).glob(f"{prefix}*"))
            if p.is_dir() and p.name[len(prefix):].isdigit()}


def survival_table(agents: dict[str, dict[int, Path]], tag: str) -> pd.DataFrame:
    """Step and episode survival over seeds (`analysis.episodes.SurvivalOverSeeds`) of every agent.

    Args:
        agents: Agent label -> seed -> rollout folder.
        tag: Env split tag, "valenv" or "testenv".
    """
    rows = {label: asdict(survival_over_seeds(per_seed)) for label, folders in agents.items()
            if not (per_seed := survival_per_seed(folders, tag)).empty}
    return pd.DataFrame.from_dict(rows, orient="index")


def classify_performance(steps_pct: float, reference_pct: float, threshold: float = PERFORMANCE_THRESHOLD_PP) -> str:
    """RQ1: "better", "worse" or "on par" relative to the reference's mean step survival (percentage points)."""
    if steps_pct >= reference_pct + threshold:
        return "better"
    if steps_pct <= reference_pct - threshold:
        return "worse"
    return "on par"


def hpo_importances(study: optuna.Study) -> pd.Series:
    """fANOVA importance of every hyperparameter (complete trials), sorted descending."""
    importances = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    return pd.Series(importances, name="importance")


def best_trials(study: optuna.Study, k: int = 5, lower_bound: float = 1e-4) -> pd.DataFrame:
    """The k best complete trials with their betas, and whether each beta lies within 10x of the lower bound.

    Columns: number, value, the two beta parameters and `<beta>_near_lower_bound`.
    """
    complete = [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]
    rows = []
    for trial in sorted(complete, key=lambda t: t.value)[:k]:
        row = {"number": trial.number, "value": trial.value}
        for name in BETA_PARAMS:
            beta = trial.params.get(name, np.nan)
            row[name] = beta
            row[f"{name}_near_lower_bound"] = bool(beta < 10 * lower_bound)
        rows.append(row)
    return pd.DataFrame(rows)


def seed_correlations(paths: AnalysisPaths, states: StateSet, split: str, kind: str,
                      edge_type: str = "latent") -> pd.DataFrame:
    """Pearson r between the mean graphs (deviation from the prior) of every seed pair of a model kind.

    Uses the same pairs as `variance_table` (at least `MIN_STATES` valid states).

    Returns:
        One row per seed pair: seed_a, seed_b, r.
    """
    records = load_records(paths, kind, split)
    seeds = list(records)
    valid = edge_cells(states, edge_type)
    means = mean_graphs(deviation_from_prior([r.edge_probs for r in records.values()], states.prior), valid)
    keep = kept_pairs(valid)
    rows = [{"seed_a": seeds[a], "seed_b": seeds[b], "r": pearson(means[a, keep], means[b, keep])}
            for a in range(len(seeds)) for b in range(a + 1, len(seeds))]
    return pd.DataFrame(rows, columns=["seed_a", "seed_b", "r"])


def seed_mean_graphs(paths: AnalysisPaths, states: StateSet, split: str, kind: str,
                     edge_type: str = "latent") -> pd.DataFrame:
    """Mean graph (deviation from the prior) of every seed over the pairs of `seed_correlations`.

    Returns:
        One column per seed ("seed <s>"), one row per kept pair.
    """
    records = load_records(paths, kind, split)
    valid = edge_cells(states, edge_type)
    means = mean_graphs(deviation_from_prior([r.edge_probs for r in records.values()], states.prior), valid)
    return pd.DataFrame(means[:, kept_pairs(valid)].T, columns=[f"seed {s}" for s in records])


def seed_pair_frame(paths: AnalysisPaths, states: StateSet, split: str, kind: str) -> pd.DataFrame:
    """Per seed pair and state: graph distance on latent pairs (NaN without graphs), same top action, JS divergence.

    Returns:
        Columns: seed_a, seed_b, state, distance, same_top, js.
    """
    records = load_records(paths, kind, split)
    seeds = list(records)
    has_graphs = all(r.edge_probs is not None for r in records.values())
    probs = [r.edge_probs for r in records.values()] if has_graphs else None
    pairs = pair_agreements([r.policy for r in records.values()], probs, states.latent_mask if has_graphs else None)
    frames = [pd.DataFrame({"seed_a": seeds[p.seeds[0]], "seed_b": seeds[p.seeds[1]], "state": np.arange(len(p.js)),
                            "distance": p.distance, "same_top": p.same_top, "js": p.js}) for p in pairs]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["seed_a", "seed_b", "state", "distance", "same_top", "js"])


def tutor_logprob(policy: np.ndarray, states: StateSet) -> np.ndarray:
    """log π(Tutor action) per state [n] (probabilities clipped at 1e-30)."""
    return np.log(np.clip(policy[np.arange(len(states)), states.tutor_action], 1e-30, None))


def seed_logprob_difference(paths: AnalysisPaths, states: StateSet, split: str, kind: str) -> float:
    """Mean |log π_s(Tutor action) - log π_t(Tutor action)| over states and seed pairs: the IG panel's reference."""
    logp = [tutor_logprob(r.policy, states) for r in load_records(paths, kind, split).values()]
    return float(np.mean([np.abs(logp[a] - logp[b]).mean()
                          for a in range(len(logp)) for b in range(a + 1, len(logp))]))


def mean_graph_frame(paths: AnalysisPaths, states: StateSet, split: str, edge_type: str = "latent") -> pd.DataFrame:
    """Mean edge probability per pair of the Junior and the Senior of every seed (pairs with >= `MIN_STATES` states).

    Returns:
        Columns: seed, pair, junior, senior.
    """
    juniors, seniors = load_records(paths, "junior", split), load_records(paths, "senior", split)
    valid = edge_cells(states, edge_type)
    keep = np.flatnonzero(kept_pairs(valid))
    frames = []
    for seed in sorted(set(juniors) & set(seniors)):
        means = mean_graphs(np.stack([juniors[seed].edge_probs, seniors[seed].edge_probs]), valid)
        frames.append(pd.DataFrame({"seed": seed, "pair": keep, "junior": means[0, keep], "senior": means[1, keep]}))
    return pd.concat(frames, ignore_index=True)


def latent_edge_probs(paths: AnalysisPaths, states: StateSet, split: str, kind: str) -> np.ndarray:
    """Edge probabilities of all latent pairs of real nodes, pooled over states and seeds of a model kind [m]."""
    return np.concatenate([r.edge_probs[states.latent_mask] for r in load_records(paths, kind, split).values()])


def hpo_trials(study: optuna.Study) -> pd.DataFrame:
    """Objective value and parameters (short names, after the last ".") of every complete trial."""
    complete = [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE]
    return pd.DataFrame([{"number": t.number, "value": t.value,
                          **{name.split(".")[-1]: v for name, v in t.params.items()}} for t in complete])
