"""
Wall-clock time per phase of an RLlib PPO run (sampling, learning, evaluation), read from TensorBoard.

RLlib's old API stack logs its timers (`timers/sample_time_ms`, ...) as the mean over the last
`TIMER_WINDOW` iterations (`ray.util.timer._Timer`). `unsmooth_window_mean` recovers the per-iteration
values. Evaluation has no timer of its own; it is the rest of the iteration's wall-clock time
(`time_this_iter_s`) after the training step, which also contains small overheads (callbacks, logging).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.training_curves import load_scalars

TIMER_WINDOW = 10
TIMER_TAGS = {
    "total_s": "ray/tune/time_this_iter_s",
    "training_ms": "ray/tune/timers/training_iteration_time_ms",
    "sampling_ms": "ray/tune/timers/sample_time_ms",
    "learning_ms": "ray/tune/timers/learn_time_ms",
    "sync_ms": "ray/tune/timers/synch_weights_time_ms",
}
PHASES = ("sampling", "learning", "evaluation")


def unsmooth_window_mean(means: np.ndarray, window: int = TIMER_WINDOW) -> np.ndarray:
    """Per-iteration values from a running mean over the last `window` values.

    Args:
        means: Shape (n,); entry k is the mean of values 0..k, over at most the last `window` of them.
        window: Size of the moving window.

    Returns:
        Shape (n,), the original values.
    """
    values = np.empty_like(means, dtype=float)
    for k, mean in enumerate(means):
        if k < window:
            previous_sum = means[k - 1] * k if k > 0 else 0.0
            values[k] = mean * (k + 1) - previous_sum
        else:
            values[k] = window * (mean - means[k - 1]) + values[k - window]
    return values


def phase_times(trial_dir: Path) -> pd.DataFrame:
    """Seconds spent per phase in each training iteration of one Tune trial.

    Args:
        trial_dir: Tune trial directory with the run's TensorBoard event file(s).

    Returns:
        One row per iteration with columns `iteration`, `sampling`, `learning`, `sync`,
        `evaluation` (rest of the iteration after the training step, clipped at 0) and `total`, in seconds.
    """
    raw = load_scalars(trial_dir, TIMER_TAGS)
    timers = {name: unsmooth_window_mean(raw[f"{name}_ms"].to_numpy()) / 1000.0
              for name in ("training", "sampling", "learning", "sync")}
    return pd.DataFrame({
        "iteration": raw["iteration"],
        "sampling": timers["sampling"],
        "learning": timers["learning"],
        "sync": timers["sync"],
        "evaluation": np.clip(raw["total_s"].to_numpy() - timers["training"], 0.0, None),
        "total": raw["total_s"],
    })


def phase_shares(trial_dir: Path) -> pd.Series:
    """Share of a trial's total wall-clock time spent in each phase.

    Args:
        trial_dir: Tune trial directory with the run's TensorBoard event file(s).

    Returns:
        Fractions indexed by `PHASES`; weight synchronisation (< 1 %) is not included.
    """
    times = phase_times(trial_dir)
    return times[list(PHASES)].sum() / times["total"].sum()
