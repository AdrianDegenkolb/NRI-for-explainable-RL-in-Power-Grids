"""
Latent-graph terms of the Junior (imitation pretraining of a relation-aware policy, e.g. RAPPO).

Loss = cross-entropy + beta_line * KL(line pairs) + beta_latent * KL(latent pairs), with the per-state prior of
`rarl.prior.batched_prior` (real nodes only), as in the PPO loss (`rarl_rllib.common.apply_ra_kl_loss`).
The Gumbel-Softmax temperature tau falls from tau_start to tau_end over the first `anneal_epochs` epochs
(cosine, per gradient step); model selection, early stopping and pruning only consider later epochs.

Training uses hard Gumbel samples ("sample" graph mode), validation and predictions the rounded posterior
("round"), like RL sampling vs evaluation.

Config (`cfg.relation_awareness`, see configs/rllib/relation_awareness/rappo36.yaml): loss.beta_graph_edges,
loss.beta_non_graph_edges, prior.prior_prob_for_graph_edge (p1), prior.temperature (kappa),
latent_space.num_edge_types, sampling.junior_tau_start, sampling.tau_end and sampling.junior_anneal_fraction
(share of `imitation.epochs`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from omegaconf import DictConfig
from torch import nn, Tensor

from grid2op_env.observation_converter import EDGE_INDEX, EDGE_MASK, NODE_MASK, NODES
from rarl import compute_ra_kl_loss
from rarl.annealing import cosine_anneal
from rarl.prior import PriorBatch, batched_prior, resolve_node_mask
from rarl_rllib.model import RARLModel

# Edge probabilities in this range count as undecided (graph health: undecided_share).
UNDECIDED_RANGE = (0.1, 0.9)


@dataclass
class GraphRegularization:
    """Latent-graph settings of the Junior.

    Attributes:
        beta_line: KL weight of line pairs.
        beta_latent: KL weight of latent (non-line) pairs.
        prob_line_edge: p1, prior existence probability of line pairs.
        kappa: Extra edges the prior expects, as a fraction of the line pairs.
        num_edge_types: K (last type = no edge).
        tau_start: Gumbel-Softmax temperature at the first step.
        tau_end: Temperature after annealing (kept by the Senior).
        anneal_epochs: Epochs of the tau decay; selection starts after them.
    """

    beta_line: float
    beta_latent: float
    prob_line_edge: float
    kappa: float
    num_edge_types: int
    tau_start: float
    tau_end: float
    anneal_epochs: int


def graph_regularization_from_config(cfg: DictConfig) -> GraphRegularization | None:
    """Junior settings from `cfg.relation_awareness`; None for models without an encoder.

    Args:
        cfg: Full Hydra config (`model`, `relation_awareness`, `imitation.epochs`).

    Returns:
        The settings, or None if `cfg.model.encoder` is null.
    """
    if cfg.model.get("encoder") is None:
        return None
    ra = cfg.relation_awareness
    fraction = ra.sampling.get("junior_anneal_fraction", 0.0)
    return GraphRegularization(
        beta_line=ra.loss.beta_graph_edges,
        beta_latent=ra.loss.beta_non_graph_edges,
        prob_line_edge=ra.prior.prior_prob_for_graph_edge,
        kappa=ra.prior.temperature,
        num_edge_types=ra.latent_space.num_edge_types,
        tau_start=ra.sampling.junior_tau_start,
        tau_end=ra.sampling.tau_end,
        anneal_epochs=math.ceil(fraction * cfg.imitation.epochs),
    )


def is_relation_aware(model: nn.Module) -> bool:
    """Whether the model infers latent graphs (has a posterior and graph modes)."""
    return isinstance(model, RARLModel)


def set_graph_mode(model: nn.Module, mode: str) -> None:
    """Set the graph mode of a relation-aware model; no-op for other models."""
    if is_relation_aware(model):
        model.set_graph_mode(mode)


def tau_at(step: int, steps_per_epoch: int, reg: GraphRegularization) -> float:
    """Temperature at gradient step `step` (cosine from tau_start to tau_end over the annealing epochs)."""
    return cosine_anneal(step, reg.anneal_epochs * steps_per_epoch, reg.tau_start, reg.tau_end)


def prior_for(obs: dict[str, Tensor], reg: GraphRegularization) -> PriorBatch:
    """Per-state prior of a batch of observations (NODES [B, N, F], EDGE_INDEX, EDGE_MASK, optional NODE_MASK)."""
    B, N = obs[NODES].shape[:2]
    node_mask = resolve_node_mask(obs.get(NODE_MASK), B, N, obs[NODES].device)
    return batched_prior(obs[EDGE_INDEX], obs[EDGE_MASK], node_mask, reg.prob_line_edge, reg.kappa,
                         reg.num_edge_types)


def graph_kl(model: RARLModel, obs: dict[str, Tensor], reg: GraphRegularization) -> tuple[Tensor, dict[str, Tensor]]:
    """Weighted KL term of the last forward pass and its unweighted parts.

    Args:
        model: Relation-aware model after a forward pass on `obs`.
        obs: The batch observations.
        reg: Junior settings.

    Returns:
        `(loss, stats)`: beta-weighted KL (scalar) and stats with `kl_line`, `kl_latent` (mean KL per pair).
    """
    prior = prior_for(obs, reg)
    loss, stats = compute_ra_kl_loss(model.get_posterior(), prior.prior, prior.line_mask, reg.beta_line,
                                     reg.beta_latent, pair_mask=prior.pair_mask)
    return loss, {"kl_line": stats["kl_graph_edges"], "kl_latent": stats["kl_latent_edges"]}


def graph_health(posterior: Tensor, prior: PriorBatch) -> dict[str, Tensor]:
    """Per-state graph health of a batch (means over pairs of real nodes).

    Args:
        posterior: Edge-type posterior [B, E, K].
        prior: Prior of the same batch (masks).

    Returns:
        Tensors [B]: `density` (mean edge probability over latent pairs) and `undecided_share` (share of edge
        probabilities in UNDECIDED_RANGE over all real pairs; low = nearly discrete graphs, so rounding them
        changes little).
    """
    q = posterior[..., :-1].sum(dim=-1)  # existence probability [B, E]
    latent = prior.pair_mask & ~prior.line_mask
    undecided = (q >= UNDECIDED_RANGE[0]) & (q <= UNDECIDED_RANGE[1])
    density = (q * latent).sum(dim=1) / latent.sum(dim=1).clamp(min=1)
    undecided_share = (undecided & prior.pair_mask).sum(dim=1) / prior.pair_mask.sum(dim=1).clamp(min=1)
    return {"density": density, "undecided_share": undecided_share.float()}
