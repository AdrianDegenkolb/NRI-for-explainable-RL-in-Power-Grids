"""
Graph agreement vs action agreement between seeds, and Junior vs Senior ("RAPPO on 36 Final", 3.3 and 3.4).

For a seed pair (s, t) and state n:
    graph distance  g_st(n) = mean over latent pairs of real nodes of |D[s,n,e] - D[t,n,e]|
                    (optionally weighted per pair, e.g. by integrated gradients)
    action agreement: same top action, and the Jensen-Shannon divergence between the policies.
The prior is the same for both seeds, so D[s] - D[t] = P[s] - P[t].
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from analysis.latent_graphs.variance import masked_mean, pearson

N_PERMUTATIONS = 1000


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence (nats) between distributions [n, A] row by row -> [n].

    Computed in float64: in float32, (p + q) / 2 of a subnormal p rounds to 0 and the log diverges.
    """
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    m = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a > 0, a * (np.log(np.where(a > 0, a, 1.0)) - np.log(np.where(a > 0, b, 1.0))), 0.0).sum(1)

    return np.maximum((kl(p, m) + kl(q, m)) / 2, 0.0)  # >= 0 despite rounding


def graph_distance(P_s: np.ndarray, P_t: np.ndarray, cells: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Per-state (weighted) mean |P_s - P_t| over the selected cells [n, E] -> [n] (NaN without cells).

    Args:
        P_s, P_t: Edge probabilities of two models [n, E].
        cells: Pairs to compare per state [n, E] (bool), e.g. `StateSet.latent_mask`.
        weights: Optional non-negative weight per cell [n, E] (e.g. mean |IG| of the two seeds).
    """
    w = cells.astype(np.float64) if weights is None else np.where(cells, weights, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w * np.abs(P_s - P_t)).sum(axis=1) / w.sum(axis=1)


@dataclass
class PairAgreement:
    """Graph and action agreement of one seed pair per state [n]."""

    seeds: tuple[int, int]
    distance: np.ndarray
    same_top: np.ndarray
    js: np.ndarray


def pair_agreements(policies: list[np.ndarray], edge_probs: list[np.ndarray] | None, cells: np.ndarray | None,
                    weights: list[np.ndarray] | None = None) -> list[PairAgreement]:
    """Agreement of every seed pair.

    Args:
        policies: Policy [n, A] per seed.
        edge_probs: Edge probabilities [n, E] per seed; None for models without graphs (distance is NaN).
        cells: Pairs for the graph distance [n, E].
        weights: Optional per-seed cell weights [n, E]; a pair uses the mean of its two seeds' weights.

    Returns:
        One `PairAgreement` per seed pair (order of `itertools.combinations`).
    """
    out = []
    for s, t in combinations(range(len(policies)), 2):
        if edge_probs is None:
            distance = np.full(len(policies[s]), np.nan)
        else:
            w = None if weights is None else (weights[s] + weights[t]) / 2
            distance = graph_distance(edge_probs[s], edge_probs[t], cells, w)
        out.append(PairAgreement((s, t), distance, policies[s].argmax(1) == policies[t].argmax(1),
                                 js_divergence(policies[s], policies[t])))
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation (Pearson of average ranks) over the finite pairs."""
    keep = np.isfinite(x) & np.isfinite(y)
    return pearson(rankdata(x[keep]), rankdata(y[keep]))


def residual_ranks(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """Ranks of `values` [n] minus their least-squares fit on the ranks of the covariates [n, c]."""
    X = np.column_stack([np.ones(len(values))] + [rankdata(c) for c in covariates.T])
    y = rankdata(values)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    """Spearman correlation of x and y controlling for covariates [n, c] (rank-based partial correlation)."""
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(covariates).all(axis=1)
    return pearson(residual_ranks(x[keep], covariates[keep]), residual_ranks(y[keep], covariates[keep]))


@dataclass
class CorrelationTest:
    """Pooled correlation with a permutation null (state pairing shuffled within each seed pair)."""

    r: float
    null_mean: float
    p_value: float


def pooled_spearman_test(pairs: list[PairAgreement], n_perm: int = N_PERMUTATIONS, seed: int = 0,
                         covariates: np.ndarray | None = None) -> CorrelationTest:
    """Spearman correlation between graph distance and JS divergence, pooled over seed pairs.

    Args:
        pairs: Agreements of the seed pairs.
        n_perm: Permutations of the null distribution.
        seed: Random seed.
        covariates: Optional per-state covariates [n, c] (partial correlation; repeated for every seed pair).

    Returns:
        The correlation, the null mean and the two-sided permutation p-value.
    """
    def corr(dist: list[np.ndarray]) -> float:
        x, y = np.concatenate(dist), np.concatenate([p.js for p in pairs])
        if covariates is None:
            return spearman(x, y)
        return partial_spearman(x, y, np.concatenate([covariates] * len(pairs)))

    rng = np.random.default_rng(seed)
    r = corr([p.distance for p in pairs])
    null = np.array([corr([rng.permutation(p.distance) for p in pairs]) for _ in range(n_perm)])
    p_value = (1 + np.sum(np.abs(null - null.mean()) >= abs(r - null.mean()))) / (n_perm + 1)
    return CorrelationTest(r=r, null_mean=float(null.mean()), p_value=float(p_value))


def distance_by_top_agreement(pairs: list[PairAgreement]) -> tuple[float, float]:
    """Mean graph distance in states where the pair chose the same / a different top action (pooled)."""
    distance = np.concatenate([p.distance for p in pairs])
    same = np.concatenate([p.same_top for p in pairs])
    return float(np.nanmean(distance[same])), float(np.nanmean(distance[~same]))


def action_agreement(pairs: list[PairAgreement]) -> tuple[float, float]:
    """Pooled share of states with the same top action and mean JS divergence (also for GNN Seniors)."""
    return (float(np.mean(np.concatenate([p.same_top for p in pairs]))),
            float(np.mean(np.concatenate([p.js for p in pairs]))))


def regret(policy: np.ndarray, max_rho: np.ndarray) -> np.ndarray:
    """Max rho of the top action minus that of the best valid action [n].

    NaN where the top action is invalid (see `invalid_choice`) or no action is valid.
    """
    best = max_rho.min(axis=1)
    chosen = max_rho[np.arange(len(policy)), policy.argmax(axis=1)]
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(chosen) & np.isfinite(best), chosen - best, np.nan)


def invalid_choice(policy: np.ndarray, max_rho: np.ndarray) -> np.ndarray:
    """Whether the top action is invalid (simulation failed or masked, max rho inf) [n]."""
    return ~np.isfinite(max_rho[np.arange(len(policy)), policy.argmax(axis=1)])


@dataclass
class JuniorSeniorChange:
    """How RL changed one seed's graphs (3.4)."""

    mean_abs_change: float
    mean_graph_r: float


def junior_vs_senior(P_junior: np.ndarray, P_senior: np.ndarray, cells: np.ndarray) -> JuniorSeniorChange:
    """Mean |P_Senior - P_Junior| over the cells and Pearson r between the two mean graphs (pairs with cells)."""
    change = float(np.abs(P_senior - P_junior)[cells].mean())
    has_cells = cells.any(axis=0)
    r = pearson(masked_mean(P_junior, cells)[has_cells], masked_mean(P_senior, cells)[has_cells])
    return JuniorSeniorChange(mean_abs_change=change, mean_graph_r=r)
