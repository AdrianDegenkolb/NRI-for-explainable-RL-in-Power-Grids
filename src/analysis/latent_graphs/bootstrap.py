"""
Confidence intervals by resampling whole chronics: consecutive states of a chronic are similar, so resampling
single states would understate the uncertainty ("RAPPO on 36 Final", section 2).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

N_BOOTSTRAP = 1000


@dataclass
class ConfidenceInterval:
    """Point estimate on all states and percentile interval over the bootstrap samples."""

    estimate: float
    low: float
    high: float


def chronic_resamples(chronic: np.ndarray, n_boot: int, seed: int = 0) -> Iterator[np.ndarray]:
    """State indices of `n_boot` resamples, each drawing as many chronics as there are, with replacement.

    Args:
        chronic: Chronic of every state [n].
        n_boot: Number of resamples.
        seed: Random seed.

    Yields:
        State indices (all states of each drawn chronic; repeated chronics repeat their states).
    """
    names = np.unique(chronic)
    members = [np.flatnonzero(chronic == name) for name in names]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[i] for i in rng.integers(len(names), size=len(names))])


def chronic_bootstrap(statistic: Callable[[np.ndarray], float], chronic: np.ndarray, n_boot: int = N_BOOTSTRAP,
                      level: float = 0.95, seed: int = 0) -> ConfidenceInterval:
    """Chronic-bootstrap interval of a statistic of the states.

    Args:
        statistic: Function of state indices -> value (indices may repeat).
        chronic: Chronic of every state [n].
        n_boot: Number of resamples.
        level: Coverage of the percentile interval.
        seed: Random seed.

    Returns:
        The estimate on all states and the interval (NaN values of resamples are ignored).
    """
    values = np.array([statistic(index) for index in chronic_resamples(chronic, n_boot, seed)])
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(values, [tail, 100 - tail])
    return ConfidenceInterval(estimate=float(statistic(np.arange(len(chronic)))), low=float(low), high=float(high))


def chronic_bootstrap_many(statistics: Callable[[np.ndarray], dict[str, float]], chronic: np.ndarray,
                           n_boot: int = N_BOOTSTRAP, level: float = 0.95, seed: int = 0) -> dict[str, ConfidenceInterval]:
    """Like `chronic_bootstrap` for several statistics computed together (one call per resample).

    Args:
        statistics: Function of state indices -> {name: value}.
        chronic: Chronic of every state [n].
        n_boot: Number of resamples.
        level: Coverage of the percentile intervals.
        seed: Random seed.

    Returns:
        One interval per statistic name.
    """
    samples = [statistics(index) for index in chronic_resamples(chronic, n_boot, seed)]
    estimate = statistics(np.arange(len(chronic)))
    tail = (1 - level) / 2 * 100
    out = {}
    for name, value in estimate.items():
        low, high = np.nanpercentile([sample[name] for sample in samples], [tail, 100 - tail])
        out[name] = ConfidenceInterval(estimate=float(value), low=float(low), high=float(high))
    return out
