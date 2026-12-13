"""
Integrated gradients of the latent graph ("RAPPO on 36 Final", 4.1).

IG moves from a baseline graph to the actual graph (the soft posterior) in `steps` straight-line steps and
attributes the change of the output to the individual pairs. The output is the log-probability of the Tutor's
action, the inputs are the existence probabilities q; the encoder is bypassed (graph transform), node features are
kept. Attributions add up to output(actual) - output(baseline) up to the Riemann error, reported per state as
the completeness error.

Baselines: "prior" (learned deviations), "mean" (the seed's mean graph: state-specific part), "empty" (message
passing at all).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import torch
import torch.nn.functional as F
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from torch import Tensor

from analysis.latent_graphs.graph_ablation import constant_transform
from analysis.latent_graphs.recording import batches, edge_probabilities
from analysis.latent_graphs.states import StateSet
from imitation.pretrain import eval_mode, policy_logits

BaselineKind = Literal["prior", "mean", "empty"]
BASELINES: tuple[str, ...] = get_args(BaselineKind)
IG_STEPS = 64  # empty-graph baseline: ~6 % completeness error with 32 steps


@dataclass
class IGResult:
    """Integrated gradients on a state set (n states, E pairs).

    Attributions are 0 outside the pairs of real nodes.

    Attributes:
        attributions: Per-pair attribution [n, E] (float32).
        total_effect: log pi(tutor action | actual graph) - log pi(tutor action | baseline) [n].
        completeness_error: |sum of attributions - total effect| [n].
    """

    attributions: np.ndarray
    total_effect: np.ndarray
    completeness_error: np.ndarray

    def save(self, path) -> None:
        """Write the result as one .npz."""
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path) -> "IGResult":
        """Read a result written by `save`."""
        with np.load(path) as data:
            return cls(**{k: data[k] for k in data.files})


def baseline_q(kind: BaselineKind, states: StateSet, index: np.ndarray, mean_q: np.ndarray | None) -> Tensor:
    """Baseline existence probabilities [B, E] of the states `index`."""
    if kind == "prior":
        return torch.as_tensor(states.prior[index])
    if kind == "mean":
        if mean_q is None:
            raise ValueError("The mean-graph baseline needs the seed's mean graph")
        return torch.as_tensor(mean_q)[None].expand(len(index), -1).clone()
    if kind == "empty":
        return torch.zeros(len(index), states.prior.shape[1])
    raise ValueError(f"Unknown baseline {kind!r}, expected one of {BASELINES}")


def target_log_prob(model: TorchModelV2, obs: dict[str, Tensor], target: Tensor) -> Tensor:
    """log pi(target | obs) [B] under the model's current graph mode and transform."""
    return F.log_softmax(policy_logits(model, obs), dim=-1).gather(1, target[:, None]).squeeze(1)


def output_at(model: TorchModelV2, obs: dict[str, Tensor], target: Tensor, q: Tensor) -> Tensor:
    """log pi(target) [B] with the graph replaced by existence probabilities q [B, E] (no gradients)."""
    model.set_graph_transform(constant_transform(q))
    with torch.no_grad():
        return target_log_prob(model, obs, target)


def ig_batch(model: TorchModelV2, obs: dict[str, Tensor], target: Tensor, base: Tensor,
             steps: int = IG_STEPS) -> tuple[Tensor, Tensor]:
    """Integrated gradients of one batch (model in soft graph mode).

    Args:
        model: Relation-aware policy network.
        obs: Batch observations.
        target: Action whose log-probability is explained [B].
        base: Baseline existence probabilities [B, E] (on the model's device).
        steps: Midpoint Riemann steps.

    Returns:
        `(attributions [B, E], total_effect [B])`, attributions 0 outside pairs of real nodes.
    """
    model.set_graph_transform(None)  # the actual posterior comes from the encoder
    with torch.no_grad():
        policy_logits(model, obs)
        actual = edge_probabilities(model)
        pairs = model.get_pair_mask()
    grads = torch.zeros_like(actual)
    for k in range(steps):
        q = (base + (k + 0.5) / steps * (actual - base)).detach().requires_grad_(True)
        model.set_graph_transform(constant_transform(q))
        grads += torch.autograd.grad(target_log_prob(model, obs, target).sum(), q)[0]
    attributions = torch.where(pairs, (actual - base) * grads / steps, torch.zeros_like(grads))
    effect = output_at(model, obs, target, actual) - output_at(model, obs, target, base)
    return attributions, effect


def integrated_gradients(model: TorchModelV2, states: StateSet, kind: BaselineKind, device: torch.device,
                         mean_q: np.ndarray | None = None, steps: int = IG_STEPS,
                         batch_size: int = 64) -> IGResult:
    """Integrated gradients of the Tutor action's log-probability on every state of the set.

    Args:
        model: Relation-aware policy network.
        states: The state set.
        kind: Baseline graph ("prior", "mean" or "empty").
        device: Device of the model.
        mean_q: The seed's mean graph [E] (kind "mean" only; `graph_ablation.mean_graph` of its val record).
        steps: Midpoint Riemann steps.
        batch_size: States per batch.

    Returns:
        The attributions, total effects and completeness errors.
    """
    model.eval()
    model.set_graph_mode("soft")
    attributions, effects = [], []
    try:
        for index in batches(len(states), batch_size):
            obs = states.torch_obs(index, device)
            target = torch.as_tensor(states.tutor_action[index]).long().to(device)
            attr, effect = ig_batch(model, obs, target, baseline_q(kind, states, index, mean_q).to(device), steps)
            attributions.append(attr.cpu())
            effects.append(effect.cpu())
    finally:
        model.set_graph_transform(None)
        eval_mode(model)
    attr, effect = torch.cat(attributions).numpy(), torch.cat(effects).numpy()
    return IGResult(attributions=attr.astype(np.float32), total_effect=effect,
                    completeness_error=np.abs(attr.sum(axis=1) - effect))
