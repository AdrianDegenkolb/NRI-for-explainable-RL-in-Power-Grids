"""
Key-result figures of "RAPPO on 36 Final", one per claim, for experiments/rappo36_results.ipynb.

    performance_figure      1. the learned graph gives no survival advantage over the fixed graph
    seed_agreement_figure   2. every seed learns its own graph, and graph differences don't explain action differences
    relevance_figure        3. the policy uses the graph, but survival barely depends on it
    imitation_figure        4. RL changes the learned graph little, and edges stay undecided
    hpo_figure              5. apart from the prior, the HPO doesn't care about the graph parameters

Every function takes the per-seed data of `analysis.latent_graphs.results` and returns the figure. Per-seed values
are dots, means are bars or lines.
"""
from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Categorical colors in fixed order, one per model (never by rank).
COLORS = {
    "RAPPO Senior": "#257de0",
    "Substation GNN Senior": "#f47230",
    "No-edges Senior": "#00b894",
    "RAPPO Junior": "#6a4ce2",
    "Untrained": "#8c8c8c",
}
KIND_LABELS = {"junior": "RAPPO Junior", "senior": "RAPPO Senior", "untrained": "Untrained",
               "gnn": "Substation GNN Senior"}
NEUTRAL = "#8c8c8c"
UNDECIDED = (0.1, 0.9)  # edge probabilities counted as undecided (`graph_health`)


def style_axes(ax: Axes) -> None:
    """Recessive axes: no top/right spines, light horizontal grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def dots_with_mean(ax: Axes, groups: dict[str, np.ndarray], colors: list[str],
                   fmt: str | Callable[[float], str] = "{:.2f}") -> None:
    """One column per group: per-seed dots (jittered), mean bar with a ±1 SD line, mean labelled above.

    Args:
        ax: Target axes.
        groups: Label -> per-seed values.
        colors: Color per group.
        fmt: Format string or function of the mean label.
    """
    rng = np.random.default_rng(0)
    for i, ((label, values), color) in enumerate(zip(groups.items(), colors)):
        values = np.asarray(values, float)
        mean = np.nanmean(values)
        ax.bar(i, mean, 0.6, color=color, alpha=0.25, edgecolor="none")
        if len(values) > 1:
            sd = np.nanstd(values, ddof=1)
            ax.errorbar(i, mean, yerr=sd, color=color, capsize=4, lw=1.5)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=30, color=color, zorder=3,
                   edgecolor="white", lw=0.8)
        label = fmt(mean) if callable(fmt) else fmt.format(mean)
        ax.annotate(label, (i, mean), xytext=(14, 0), textcoords="offset points", va="center",
                    fontsize=9, color="#191919")
    ax.set_xticks(range(len(groups)), list(groups), rotation=15, ha="right")
    style_axes(ax)


def performance_figure(survival: dict[str, pd.Series], threshold: float = 5.0) -> Figure:
    """Claim 1: test step survival per seed of every agent, with the ±threshold band around the Substation GNN.

    Args:
        survival: Agent label (keys of `COLORS`) -> mean step survival (%) per seed.
        threshold: Half width (pp) of the "on par" band of RQ1.
    """
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    reference = survival.get("Substation GNN Senior")
    if reference is not None:
        ref = reference.mean()
        ax.axhspan(ref - threshold, ref + threshold, color=COLORS["Substation GNN Senior"], alpha=0.08, lw=0)
        ax.text(len(survival) - 0.5, ref + threshold, f"GNN ± {threshold:g} pp (on par)", ha="right", va="bottom",
                fontsize=8, color="#666666")
    dots_with_mean(ax, {k: v.to_numpy() for k, v in survival.items()}, [COLORS[k] for k in survival], "{:.1f}")
    ax.set(ylabel="test step survival (%)", title="1. RAPPO ≈ Substation GNN > no edges",
           ylim=(0, 100))
    return fig


def seed_agreement_figure(correlations: dict[str, pd.DataFrame], senior_pairs: pd.DataFrame,
                          same_top: dict[str, pd.DataFrame], example: pd.DataFrame | None = None) -> Figure:
    """Claim 2: seeds' graphs agree weakly, and their graph distance doesn't track their action agreement.

    Args:
        correlations: Model label -> `results.seed_correlations` (Pearson r of the mean graphs per seed pair).
        senior_pairs: `results.seed_pair_frame` of the RAPPO Seniors (distance, same_top per seed pair and state).
        same_top: Model label -> `results.seed_pair_frame` (only `same_top` is used).
        example: Optional mean graphs of two seeds (columns: the two seed labels) for a scatter panel.
    """
    n_panels = 3 + (example is not None)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.3 * n_panels, 4), constrained_layout=True)
    fig.suptitle("2. Every seed learns its own graph", fontweight="bold")
    axes = list(axes)
    if example is not None:
        ax = axes.pop(0)
        a, b = example.columns
        ax.scatter(example[a], example[b], s=6, alpha=0.4, color=COLORS["RAPPO Senior"], edgecolor="none")
        ax.axhline(0, color=NEUTRAL, lw=0.5)
        ax.axvline(0, color=NEUTRAL, lw=0.5)
        r = np.corrcoef(example[a], example[b])[0, 1]
        ax.set(xlabel=f"{a}: mean P − prior", ylabel=f"{b}: mean P − prior",
               title=f"Senior mean graphs, latent pairs (r = {r:.2f})")
        style_axes(ax)

    ax = axes[0]
    dots_with_mean(ax, {k: v.r.to_numpy() for k, v in correlations.items()}, [COLORS[k] for k in correlations])
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    ax.set(ylabel="Pearson r between seeds' mean graphs", title="Graph agreement (latent pairs, per seed pair)",
           ylim=(-0.1, 1))

    ax = axes[1]
    shares = {k: v.groupby(["seed_a", "seed_b"]).same_top.mean().to_numpy() for k, v in same_top.items()}
    dots_with_mean(ax, shares, [COLORS[k] for k in shares])
    ax.set(ylabel="share of states with the same top action", title="Action agreement (per seed pair)", ylim=(0, 1))

    ax = axes[2]
    bins = np.linspace(*np.nanpercentile(senior_pairs.distance, [0.5, 99.5]), 40)
    for same, color, label in ((True, COLORS["RAPPO Senior"], "same top"), (False, NEUTRAL, "different top")):
        d = senior_pairs.distance[senior_pairs.same_top == same]
        ax.hist(d, bins=bins, density=True, histtype="step", lw=2, color=color,
                label=f"{label}: mean {d.mean():.3f}")
    ax.set(xlabel="graph distance between two seeds (mean |ΔP|)", ylabel="density",
           title="Senior seed pairs: distance vs action")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axes(ax)
    return fig


def factor_label(nats: float) -> str:
    """A change in log-probability as the factor on the probability, e.g. 0.69 -> "×2.0"."""
    return f"×{np.exp(nats):.1f}"


def factor_axis(ax: Axes, top_nats: float) -> None:
    """Y axis in nats, ticked and labelled as factors on the probability (×1, ×2, ×5, ...) up to `top_nats`."""
    factors = [f for f in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if np.log(f) <= top_nats * 1.05]
    ax.set_yticks(np.log(factors), [f"×{f}" for f in factors])
    ax.set_ylim(0, top_nats * 1.1)


def relevance_figure(ig: pd.DataFrame, ablation_policy: pd.DataFrame, ablation_survival: pd.DataFrame,
                     threshold: float = 5.0, seed_difference: float | None = None) -> Figure:
    """Claim 3: the graph moves the policy (IG, changed top actions) but survival changes little.

    Args:
        ig: `results.ig_table` (Seniors are used).
        ablation_policy: `results.ablation_policy_table` (Seniors are used).
        ablation_survival: `results.ablation_survival_per_seed`.
        threshold: Half width (pp) of the "neutral" band.
        seed_difference: Optional reference for the IG panel: mean |Δ log π(Tutor action)| between two seeds
            (`results.seed_logprob_difference`), drawn as a dashed line.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    fig.suptitle("3. The Senior uses its graph, but survival barely depends on it", fontweight="bold")
    color = COLORS["RAPPO Senior"]
    senior_ig = ig[ig.model == "senior"]
    ax = axes[0]
    dots_with_mean(ax, {b: g.abs_effect.to_numpy() for b, g in senior_ig.groupby("baseline", sort=False)},
                   [color] * senior_ig.baseline.nunique(), factor_label)
    top = senior_ig.abs_effect.max()
    if seed_difference is not None:
        ax.axhline(seed_difference, color="#191919", lw=0.8, ls="--")
        ax.text(-0.4, seed_difference * 0.98, f"two seeds differ by {factor_label(seed_difference)}", va="top",
                fontsize=8, color="#666666")
        top = max(top, seed_difference)
    factor_axis(ax, top)
    ax.set(ylabel="factor on π(Tutor action), typical state", xlabel="graph replaced by",
           title="IG: graph vs reference graph")

    senior_ab = ablation_policy[ablation_policy.model == "senior"]
    groups = {a: 100 * g.top_changed.to_numpy() for a, g in senior_ab.groupby("ablation", sort=False)}
    dots_with_mean(axes[1], groups, [color] * len(groups), "{:.0f} %")
    axes[1].set(ylabel="top action changed (% of states)", title="Ablation: policy change", xlabel="graph replaced by",
                ylim=(0, 100))

    ax = axes[2]
    ax.axhspan(-threshold, threshold, color=NEUTRAL, alpha=0.12, lw=0)
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    groups = {a: g.delta.to_numpy() for a, g in ablation_survival.groupby("ablation", sort=False)}
    dots_with_mean(ax, groups, [color] * len(groups), "{:+.1f}")
    ax.set(ylabel="Δ test step survival (pp)", title=f"Ablation: survival (±{threshold:g} pp = neutral)",
           xlabel="graph replaced by", ylim=(-20, 10))
    return fig


def imitation_figure(mean_graphs: pd.DataFrame, edge_probs: dict[str, np.ndarray]) -> Figure:
    """Claim 4: RL keeps the Junior's graph, and edges stay undecided.

    Args:
        mean_graphs: `results.mean_graph_frame` (Junior vs Senior mean edge probability per seed and pair).
        edge_probs: Model label -> pooled latent edge probabilities (`results.latent_edge_probs`).
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    fig.suptitle("4. RL changes the learned graph little, and edges stay undecided", fontweight="bold")

    ax = axes[0]
    ax.scatter(mean_graphs.junior, mean_graphs.senior, s=5, alpha=0.3, color=COLORS["RAPPO Senior"], edgecolor="none")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=0.8)
    r = mean_graphs.groupby("seed").apply(lambda g: np.corrcoef(g.junior, g.senior)[0, 1], include_groups=False)
    ax.set(xlabel="Junior: mean edge probability", ylabel="Senior: mean edge probability", xlim=(0, 1), ylim=(0, 1),
           title=f"Junior vs Senior, latent pairs (r = {r.min():.2f}–{r.max():.2f})")
    style_axes(ax)

    ax = axes[1]
    ax.axvspan(*UNDECIDED, color=NEUTRAL, alpha=0.12, lw=0)
    bins = np.linspace(0, 1, 41)
    for label, probs in edge_probs.items():
        share = np.mean((probs >= UNDECIDED[0]) & (probs <= UNDECIDED[1]))
        ax.hist(probs, bins=bins, density=True, histtype="step", lw=2, color=COLORS[label],
                label=f"{label} ({share:.0%} undecided)")
    ax.set(xlabel="edge probability (latent pairs)", ylabel="density", title="Edges stay undecided (shaded 0.1–0.9)")
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    style_axes(ax)
    return fig


def hpo_figure(importances: pd.Series, trials: pd.DataFrame, graph_params: list[str],
               betas: dict[str, str], lower_bound: float = 1e-4) -> Figure:
    """Claim 5: the graph hyperparameters other than the prior barely matter; betas of the best trials.

    Args:
        importances: `results.hpo_importances` (full parameter names).
        trials: `results.hpo_trials` (short parameter names).
        graph_params: Full names of the relation-awareness parameters (highlighted).
        betas: Short beta parameter name -> axis label.
        lower_bound: Lower bound of the betas' search range.
    """
    fig, axes = plt.subplots(1, 1 + len(betas), figsize=(5 + 4 * len(betas), 4), constrained_layout=True)
    fig.suptitle("5. Apart from the prior, the HPO doesn't care about the graph parameters", fontweight="bold")
    ax = axes[0]
    ordered = importances.sort_values()
    colors = [COLORS["RAPPO Senior"] if name in graph_params else NEUTRAL for name in ordered.index]
    ax.barh([name.split(".")[-1] for name in ordered.index], ordered.to_numpy(), color=colors, height=0.6)
    for y, value in enumerate(ordered.to_numpy()):
        ax.text(value, y, f" {value:.2f}", va="center", fontsize=8)
    ax.set(xlabel="fANOVA importance", title="Importance (blue = graph parameters)")
    ax.spines[["top", "right"]].set_visible(False)

    best = trials.nsmallest(5, "value")
    for ax, (name, label) in zip(axes[1:], betas.items()):
        ax.scatter(trials[name], trials.value, s=20, color=NEUTRAL, edgecolor="white", lw=0.5, label="trial")
        ax.scatter(best[name], best.value, s=40, color=COLORS["RAPPO Senior"], edgecolor="white", lw=0.8,
                   label="5 best", zorder=3)
        ax.axvline(lower_bound, color="#191919", lw=0.8, ls="--")
        ax.set(xscale="log", xlabel=label, ylabel="objective (val regret top-20, lower = better)",
               title=f"{label} vs objective")
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    return fig
