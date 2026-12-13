"""
Variability of latent graphs across states and seeds ("RAPPO on 36 Final", 3.1 and 3.2).

Input is the deviation from the prior D [S, n, E] (S seeds, n states, E pairs) and a cell mask valid [n, E]
that selects, per pair, the states the pair is analysed on: pairs of real nodes of one edge type (line or
latent). The mask depends only on the state, so it is the same for every seed. Pairs with fewer than
`min_states` valid states are left out.

Variance split per pair (two-way ANOVA with one value per cell, population variances so that
V_total = V_seed + V_state + V_int exactly):
    m       grand mean
    a_s     mean_n D[s, n] - m              V_seed  = mean_s a_s^2
    b_n     mean_s D[s, n] - m              V_state = mean_n b_n^2
    r_sn    D[s, n] - m - a_s - b_n         V_int   = mean_sn r_sn^2
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

MIN_STATES = 30  # pairs valid in fewer states are left out


def deviation_from_prior(edge_probs: list[np.ndarray], prior: np.ndarray) -> np.ndarray:
    """D [S, n, E] from the edge probabilities of S models [n, E] each and the prior [n, E]."""
    return np.stack(edge_probs).astype(np.float32) - prior[None].astype(np.float32)


def kept_pairs(valid: np.ndarray, min_states: int = MIN_STATES) -> np.ndarray:
    """Pairs with at least `min_states` valid states [E] (bool)."""
    return valid.sum(axis=0) >= min_states


def masked_mean(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Mean over states (axis -2) of the valid cells: [..., n, E] -> [..., E] (NaN without valid states)."""
    count = valid.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid, values, values.dtype.type(0)).sum(axis=-2, dtype=np.float64) / count


def mean_graphs(D: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Mean graph per seed over its valid states, [S, n, E] -> [S, E]."""
    return masked_mean(D, valid)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of two vectors (NaN if one is constant)."""
    x, y = x - x.mean(), y - y.mean()
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def seed_agreement(means: np.ndarray, pairs: np.ndarray) -> tuple[float, np.ndarray]:
    """Pearson r between the mean graphs of every seed pair, over the kept pairs (3.1).

    Args:
        means: Mean graphs [S, E].
        pairs: Kept pairs [E] (bool).

    Returns:
        `(mean_r, r)`: mean over seed pairs and the r of every seed pair (order of `itertools.combinations`).
    """
    r = np.array([pearson(means[s, pairs], means[t, pairs]) for s, t in combinations(range(len(means)), 2)])
    return float(np.nanmean(r)), r


@dataclass
class VarianceSplit:
    """Variance components per pair [E] (NaN for pairs that are left out)."""

    seed: np.ndarray
    state: np.ndarray
    interaction: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """V_total = V_seed + V_state + V_int [E]."""
        return self.seed + self.state + self.interaction


@dataclass
class VarianceInputs:
    """Deviations of the kept pairs, prepared once for many (weighted) variance splits (S seeds, n states, K pairs).

    Attributes:
        deviations: D of the kept pairs [S, n, K] (float32), 0 in invalid cells.
        sum_sq: Sum over seeds of D^2 [n, K].
        state_profile: Mean over seeds of D [n, K].
        valid: Valid cells of the kept pairs [n, K] (float32).
        pairs: Kept pairs among all E pairs [E] (bool).
    """

    deviations: np.ndarray
    sum_sq: np.ndarray
    state_profile: np.ndarray
    valid: np.ndarray
    pairs: np.ndarray


def prepare_variance(D: np.ndarray, valid: np.ndarray, min_states: int = MIN_STATES) -> VarianceInputs:
    """Keep the pairs with at least `min_states` valid states and precompute the seed sums.

    Args:
        D: Deviations from the prior [S, n, E].
        valid: Cells of the analysed edge type [n, E] (bool).
        min_states: Minimum valid states of a kept pair.
    """
    pairs = kept_pairs(valid, min_states)
    v = valid[:, pairs]
    d = np.where(v[None], D[:, :, pairs], np.float32(0)).astype(np.float32)
    return VarianceInputs(deviations=d, sum_sq=np.einsum("snk,snk->nk", d, d), state_profile=d.mean(axis=0),
                          valid=v.astype(np.float32), pairs=pairs)


def weighted_split(inputs: VarianceInputs, weights: np.ndarray | None = None) -> tuple[VarianceSplit, np.ndarray]:
    """Variance split of the kept pairs with optional state weights (e.g. bootstrap multiplicities).

    V_int is computed as V_total - V_seed - V_state (exact for the balanced table), so the residuals are never
    materialised.

    Args:
        inputs: Prepared deviations (`prepare_variance`).
        weights: Weight of every state [n]; None = 1.

    Returns:
        `(split, seed_means)`: components of the kept pairs [K] and the seeds' mean graphs [S, K].
    """
    w = inputs.valid if weights is None else inputs.valid * weights[:, None].astype(np.float32)
    count = w.sum(axis=0, dtype=np.float64)  # [K]
    S = len(inputs.deviations)
    with np.errstate(invalid="ignore", divide="ignore"):
        seed_means = np.einsum("snk,nk->sk", inputs.deviations, w, dtype=np.float64) / count
        m = seed_means.mean(axis=0)
        seed = ((seed_means - m) ** 2).mean(axis=0)
        state = np.einsum("nk,nk->k", w, (inputs.state_profile - m) ** 2, dtype=np.float64) / count
        total = np.einsum("nk,nk->k", w, inputs.sum_sq, dtype=np.float64) / (S * count) - m ** 2
    return VarianceSplit(seed=seed, state=state, interaction=np.maximum(total - seed - state, 0.0)), seed_means


def variance_split(D: np.ndarray, valid: np.ndarray, min_states: int = MIN_STATES) -> VarianceSplit:
    """Seed x state variance split of every pair over its valid states.

    Args:
        D: Deviations from the prior [S, n, E].
        valid: Cells of the analysed edge type [n, E] (bool).
        min_states: Pairs with fewer valid states are NaN.

    Returns:
        The components per pair [E].
    """
    inputs = prepare_variance(D, valid, min_states)
    kept, _ = weighted_split(inputs)
    out = VarianceSplit(*(np.full(D.shape[2], np.nan) for _ in range(3)))
    out.seed[inputs.pairs], out.state[inputs.pairs], out.interaction[inputs.pairs] = (
        kept.seed, kept.state, kept.interaction)
    return out


@dataclass
class VarianceSummary:
    """Shares of a variance split, aggregated over pairs weighted by V_total.

    Attributes:
        across_states: (V_state + V_int) / V_total: do the graphs change between observations?
        shared_dynamics: V_state / (V_state + V_int): do seeds agree on how they change?
        seed_share: V_seed / V_total: do seeds disagree on the average graph?
        n_pairs: Pairs that entered the summary.
    """

    across_states: float
    shared_dynamics: float
    seed_share: float
    n_pairs: int


def summarize(split: VarianceSplit) -> VarianceSummary:
    """Shares summed over the kept pairs (sums of components = V_total-weighted mean of the per-pair shares)."""
    keep = np.isfinite(split.total)
    seed, state, inter = (np.sum(v[keep]) for v in (split.seed, split.state, split.interaction))
    total = seed + state + inter
    nan = float("nan")
    return VarianceSummary(
        across_states=float((state + inter) / total) if total > 0 else nan,
        shared_dynamics=float(state / (state + inter)) if state + inter > 0 else nan,
        seed_share=float(seed / total) if total > 0 else nan,
        n_pairs=int(keep.sum()),
    )
