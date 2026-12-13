"""
Graph ablations ("RAPPO on 36 Final", 4.2): each seed's latent graph is replaced by

    mean     the seed's mean graph (edge probabilities averaged over the val states where the pair is real)
    prior    the per-state prior p(z | A_t)
    shuffle  the seed's own edge probabilities, permuted among the latent pairs of real nodes of each state
             (fixed random seed); line pairs are kept

and the policy is evaluated with the replacement rounded like the original graph (graph mode "round"). Used on
the fixed state sets (`ablated_policies`, `policy_change`) and in rollouts (`ablation_chooser`, via
experiments/imitation_rollout.py --graph-ablation).

Replacements are existence probabilities q; they assume K = 2 edge types (edge, no edge).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import torch
from grid2op.Observation import BaseObservation
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from torch import Tensor

from analysis.latent_graphs.agreement import js_divergence
from analysis.latent_graphs.recording import batches
from analysis.latent_graphs.states import PriorSettings, StateSet, compute_prior
from analysis.latent_graphs.variance import masked_mean
from imitation.pretrain import eval_mode, policy_logits
from rarl.nn.feature_extractor import GraphTransform

AblationKind = Literal["mean", "prior", "shuffle"]
ABLATIONS: tuple[str, ...] = get_args(AblationKind)
EFFECT_THRESHOLD_PP = 5.0  # survival change (percentage points) that counts as an effect


def two_types(q: Tensor) -> Tensor:
    """Edge-type probabilities [..., 2] (edge, no edge) from existence probabilities q [...]."""
    return torch.stack([q, 1 - q], dim=-1)


def check_two_types(posterior: Tensor) -> None:
    """Replacements are existence probabilities, so the model must have K = 2 edge types."""
    if posterior.shape[-1] != 2:
        raise ValueError(f"Graph replacements need 2 edge types, the model has {posterior.shape[-1]}")


def constant_transform(q: Tensor) -> GraphTransform:
    """Transform that replaces the graph by fixed existence probabilities q ([B, E], or [E] for every state)."""
    def transform(posterior: Tensor, pair_mask: Tensor) -> Tensor:
        check_two_types(posterior)
        return two_types(q.to(posterior.device).expand(posterior.shape[:-1]))
    return transform


def shuffle_latent(q: Tensor, latent: Tensor, generator: torch.Generator) -> Tensor:
    """Permute q [B, E] among the latent cells [B, E] of every state; other cells unchanged."""
    q = q.clone()
    for b in range(len(q)):
        cells = latent[b].nonzero().squeeze(1)
        perm = torch.randperm(len(cells), generator=generator).to(cells.device)
        q[b, cells] = q[b, cells[perm]]
    return q


def shuffle_transform(line_mask: Tensor, generator: torch.Generator) -> GraphTransform:
    """Transform that permutes the model's own edge probabilities among the latent pairs of real nodes."""
    def transform(posterior: Tensor, pair_mask: Tensor) -> Tensor:
        check_two_types(posterior)
        latent = pair_mask & ~line_mask.to(pair_mask.device)
        return two_types(shuffle_latent(posterior[..., 0], latent, generator))
    return transform


def make_transform(kind: AblationKind, prior: Tensor, line_mask: Tensor, mean_q: Tensor | None,
                   generator: torch.Generator) -> GraphTransform:
    """Graph transform of one ablation for a batch of states.

    Args:
        kind: "mean", "prior" or "shuffle".
        prior: Prior existence probabilities of the batch [B, E].
        line_mask: Line pairs of the batch [B, E].
        mean_q: The seed's mean graph [E] (kind "mean" only).
        generator: Random generator of the shuffle.

    Returns:
        The transform for `RAActorCriticModel.set_graph_transform`.
    """
    if kind == "mean":
        if mean_q is None:
            raise ValueError("The mean-graph ablation needs the seed's mean graph")
        return constant_transform(mean_q)
    if kind == "prior":
        return constant_transform(prior)
    if kind == "shuffle":
        return shuffle_transform(line_mask, generator)
    raise ValueError(f"Unknown ablation {kind!r}, expected one of {ABLATIONS}")


def mean_graph(edge_probs: np.ndarray, pair_mask: np.ndarray) -> np.ndarray:
    """A seed's mean graph [E]: q averaged over the states where the pair is real (0 if never real)."""
    return np.nan_to_num(masked_mean(edge_probs, pair_mask), nan=0.0).astype(np.float32)


@torch.no_grad()
def ablated_policies(model: TorchModelV2, states: StateSet, kind: AblationKind, device: torch.device,
                     mean_q: np.ndarray | None = None, batch_size: int = 256, seed: int = 0) -> np.ndarray:
    """Policies [n, A] on the state set with the graph replaced (rounded) according to `kind`.

    Args:
        model: Relation-aware policy network.
        states: The state set.
        kind: The ablation.
        device: Device of the model.
        mean_q: The seed's mean graph [E] (`mean_graph` of its val record; kind "mean" only).
        batch_size: States per forward pass.
        seed: Seed of the shuffle.
    """
    eval_mode(model)
    generator = torch.Generator().manual_seed(seed)
    mean = None if mean_q is None else torch.as_tensor(mean_q)
    out = []
    try:
        for index in batches(len(states), batch_size):
            model.set_graph_transform(make_transform(kind, torch.as_tensor(states.prior[index]),
                                                     torch.as_tensor(states.line_mask[index]), mean, generator))
            out.append(torch.softmax(policy_logits(model, states.torch_obs(index, device)), dim=-1).cpu())
    finally:
        model.set_graph_transform(None)
    return torch.cat(out).numpy()


@dataclass
class PolicyChange:
    """Change of the policy on a state set caused by an ablation."""

    js: float
    top_changed: float


def policy_change(original: np.ndarray, ablated: np.ndarray) -> PolicyChange:
    """Mean JS divergence to the original policy and share of states with a different top action."""
    return PolicyChange(js=float(js_divergence(original, ablated).mean()),
                        top_changed=float((original.argmax(1) != ablated.argmax(1)).mean()))


def classify_effect(delta_pp: float, threshold: float = EFFECT_THRESHOLD_PP) -> str:
    """Effect of an ablation on survival: survival(ablated) - survival(original), in percentage points."""
    if delta_pp >= threshold:
        return "positive"
    if delta_pp <= -threshold:
        return "negative"
    return "neutral"


def ablation_chooser(model: TorchModelV2, device: torch.device, kind: AblationKind, prior: PriorSettings,
                     mean_q: np.ndarray | None = None, seed: int = 0) -> Callable[[BaseObservation, dict], int]:
    """Greedy chooser for rollouts whose graphs are replaced according to `kind` (see `imitation.rollout`)."""
    eval_mode(model)
    generator = torch.Generator().manual_seed(seed)
    mean = None if mean_q is None else torch.as_tensor(mean_q)

    def choose(obs: BaseObservation, gym_obs: dict) -> int:
        batch = {k: np.asarray(v)[None] for k, v in gym_obs.items()}
        prior_q, line_mask, _ = compute_prior(batch, prior)
        model.set_graph_transform(make_transform(kind, torch.as_tensor(prior_q), torch.as_tensor(line_mask), mean,
                                                 generator))
        obs_t = {k: torch.as_tensor(v).to(device) for k, v in batch.items()}
        with torch.no_grad():
            return int(policy_logits(model, obs_t)[0].argmax().item())

    return choose
