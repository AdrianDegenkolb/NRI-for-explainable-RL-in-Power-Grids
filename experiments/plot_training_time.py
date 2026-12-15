"""
Figure: share of wall-clock time per phase (sampling, learning, evaluation) of PPO with RLlib's default MLP on
IEEE14 and the 36-bus grid (5 seeds each), for docs/summary/summary.tex:
  - 14-bus: PPO from scratch, GPU learner (2026_10_28_compare_graph_obs_spaces_IEEE14/flat_rllib_mlp);
  - 36-bus: Senior fine-tuning, CPU learner (senior/2026_11_11_IEEE36_graph_comparison_senior_v2/flat).

    PYTHONPATH=src python experiments/plot_training_time.py --results-root ~/.mnt/unicluster/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis.training_time import PHASES, phase_shares, phase_times

ROOT = Path(__file__).resolve().parents[1]
# Label -> glob of the Tune trial directories (one per seed), relative to the results root.
RUNS = {
    "14-bus\nfrom scratch": "2026_10_28_compare_graph_obs_spaces_IEEE14/flat_rllib_mlp/CustomPPO_*",
    "36-bus\nSenior": "senior/2026_11_11_IEEE36_graph_comparison_senior_v2/flat/senior_s*/CustomPPO_*",
}
EVALUATION_INTERVAL = 10
COLORS = {"sampling": "#2a78d6", "learning": "#eb6834", "evaluation": "#1baf7a"}
INK, MUTED = "#2b2b2a", "#8a8a85"


def trial_dirs(results_root: Path, pattern: str) -> list[Path]:
    """Tune trial directories matching `pattern` below `results_root`, sorted by path; fails if none match."""
    trials = sorted(p for p in results_root.glob(pattern) if p.is_dir())
    if not trials:
        raise FileNotFoundError(f"no trial directories match {results_root / pattern}")
    return trials


def iteration_table(results_root: Path, runs: dict[str, str]) -> pd.DataFrame:
    """Long table of phase seconds per iteration: columns `grid`, `phase`, `seconds`.

    Evaluation is only kept on the iterations that evaluate (every `EVALUATION_INTERVAL`-th).
    """
    rows = []
    for grid, pattern in runs.items():
        for trial in trial_dirs(results_root, pattern):
            times = phase_times(trial)
            evaluates = times["iteration"] % EVALUATION_INTERVAL == 0
            for phase in PHASES:
                values = times.loc[evaluates, phase] if phase == "evaluation" else times[phase]
                rows += [{"grid": grid, "phase": phase, "seconds": v} for v in values]
    return pd.DataFrame(rows)


def share_table(results_root: Path, runs: dict[str, str]) -> pd.DataFrame:
    """Mean (over seeds) share of total wall-clock time per phase; rows: run labels, columns: `PHASES`."""
    return pd.DataFrame({
        grid: pd.concat([phase_shares(t) for t in trial_dirs(results_root, pattern)], axis=1).mean(axis=1)
        for grid, pattern in runs.items()}).T


def style_axis(ax: plt.Axes) -> None:
    """Recessive spines, ticks and grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def plot_shares(ax: plt.Axes, shares: pd.DataFrame) -> None:
    """Stacked horizontal bars of the share of total wall-clock time per phase, labelled in percent."""
    for row, (grid, values) in enumerate(shares.iterrows()):
        left = 0.0
        for phase in PHASES:
            share = values[phase]
            ax.barh(row, share, left=left, height=0.55, color=COLORS[phase], edgecolor="white", linewidth=2)
            if share >= 0.06:
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center", color="white",
                        fontsize=8, fontweight="bold")
            left += share
    ax.set_yticks(range(len(shares)), shares.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlabel("share of total wall-clock time", color=INK, fontsize=9)
    style_axis(ax)


def main() -> None:
    """Build the share plot and save the figure as PDF and PNG; print the numbers behind it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results",
                        help="directory containing the experiment folders of RUNS (e.g. the mounted HPC results)")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/summary/figures/worker_time_shares.pdf")
    args = parser.parse_args()

    table, shares = iteration_table(args.results_root, RUNS), share_table(args.results_root, RUNS)
    print(table.groupby(["grid", "phase"])["seconds"].describe().round(1))
    print(shares.round(3))

    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    plot_shares(ax, shares)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[p]) for p in PHASES]
    fig.legend(handles, PHASES, frameon=False, fontsize=8, loc="upper center", ncols=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
