"""
Recordings of one model on a fixed state set ("RAPPO on 36 Final", section 2): edge probabilities and policy.

Models are Junior run dirs or exported Seniors (`policy_weights.pt` + `config.yaml`, see
experiments/export_policy_weights.py), or untrained models (the reference for all graph metrics). Graph
recordings use the rounded posterior (graph mode "round"), so no sampling noise enters the edge
probabilities or the policy. Models without an encoder (e.g. the Substation GNN) only record the policy.

The policy is the full softmax over all actions: the agent takes the argmax of the unmasked logits.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

from analysis.latent_graphs.states import StateSet
from imitation.graph_regularization import graph_health, is_relation_aware
from imitation.pretrain import eval_mode, policy_logits
from imitation.pretrain_run import CONFIG_FILE, WEIGHTS_FILE, build_model
from rarl.prior import PriorBatch

ROUNDED_VS_SAMPLED_SAMPLES = 20  # Gumbel samples whose mean policy is compared with the rounded policy


@dataclass
class GraphRecord:
    """Outputs of one model on a state set (n states, E pairs, A actions).

    Attributes:
        policy: Action probabilities [n, A] (rounded graphs).
        edge_probs: Existence probabilities q [n, E] (float32), None for models without an encoder.
        sampled_top: Argmax of the mean policy over `ROUNDED_VS_SAMPLED_SAMPLES` hard Gumbel samples [n];
            None if not recorded.
    """

    policy: np.ndarray
    edge_probs: np.ndarray | None = None
    sampled_top: np.ndarray | None = None

    @property
    def top_action(self) -> np.ndarray:
        """The agent's (argmax) action per state [n]."""
        return self.policy.argmax(axis=1)

    def save(self, path: Path) -> None:
        """Write the record as one .npz (absent fields are left out)."""
        arrays = {k: v for k, v in vars(self).items() if v is not None}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "GraphRecord":
        """Read a record written by `save`."""
        with np.load(path) as data:
            return cls(**{k: data[k] for k in data.files})


def load_run_config(run_dir: Path) -> DictConfig:
    """The resolved Hydra config of a Junior run dir or exported Senior."""
    return OmegaConf.load(Path(run_dir) / CONFIG_FILE)


def load_model(run_dir: Path, obs_space: gym.spaces.Space, n_actions: int, device: torch.device) -> TorchModelV2:
    """The trained policy network of a run dir, in eval mode with rounded graphs."""
    model = build_model(load_run_config(run_dir), obs_space, n_actions)
    model.load_state_dict(torch.load(Path(run_dir) / WEIGHTS_FILE, map_location=device))
    model.to(device)
    eval_mode(model)
    return model


def untrained_model(cfg: DictConfig, obs_space: gym.spaces.Space, n_actions: int, seed: int,
                    device: torch.device) -> TorchModelV2:
    """A freshly initialised network of `cfg.model` (seeded), in eval mode with rounded graphs."""
    torch.manual_seed(seed)
    model = build_model(cfg, obs_space, n_actions).to(device)
    eval_mode(model)
    return model


def batches(n: int, batch_size: int) -> list[np.ndarray]:
    """Consecutive index batches covering range(n)."""
    return [np.arange(start, min(start + batch_size, n)) for start in range(0, n, batch_size)]


def edge_probabilities(model: TorchModelV2) -> torch.Tensor:
    """Existence probabilities q [B, E] of the model's last forward pass (sum of the interaction types)."""
    return model.get_posterior()[..., :-1].sum(dim=-1)


@torch.no_grad()
def sampled_top_actions(model: TorchModelV2, obs: dict[str, torch.Tensor], n_samples: int) -> torch.Tensor:
    """Argmax of the policy averaged over `n_samples` hard Gumbel samples of the graph [B]; restores "round"."""
    model.set_graph_mode("sample")
    try:
        mean = sum(torch.softmax(policy_logits(model, obs), dim=-1) for _ in range(n_samples)) / n_samples
    finally:
        model.set_graph_mode("round")
    return mean.argmax(dim=-1)


@torch.no_grad()
def record(model: TorchModelV2, states: StateSet, device: torch.device, batch_size: int = 256,
           n_samples: int = ROUNDED_VS_SAMPLED_SAMPLES) -> GraphRecord:
    """Policy, edge probabilities and (for relation-aware models) the sampled top action on every state.

    Args:
        model: Policy network in eval mode (`load_model`, `untrained_model`).
        states: The state set.
        device: Device of the model.
        batch_size: States per forward pass.
        n_samples: Gumbel samples for `GraphRecord.sampled_top`; 0 skips them.

    Returns:
        The record.
    """
    relation_aware = is_relation_aware(model)
    policy, probs, sampled = [], [], []
    for index in batches(len(states), batch_size):
        obs = states.torch_obs(index, device)
        policy.append(torch.softmax(policy_logits(model, obs), dim=-1).cpu())
        if relation_aware:
            probs.append(edge_probabilities(model).float().cpu())
            if n_samples:
                sampled.append(sampled_top_actions(model, obs, n_samples).cpu())
    return GraphRecord(
        policy=torch.cat(policy).numpy(),
        edge_probs=torch.cat(probs).numpy() if probs else None,
        sampled_top=torch.cat(sampled).numpy() if sampled else None,
    )


def rounded_vs_sampled_agreement(rec: GraphRecord) -> float:
    """Share of states where the rounded and the sampled policy choose the same top action (section 1)."""
    return float((rec.top_action == rec.sampled_top).mean())


def record_graph_health(rec: GraphRecord, states: StateSet) -> dict[str, float]:
    """Mean density and undecided share over the states (`imitation.graph_regularization.graph_health`)."""
    q, p = torch.as_tensor(rec.edge_probs), torch.as_tensor(states.prior)
    prior = PriorBatch(prior=torch.stack([p, 1 - p], dim=-1), line_mask=torch.as_tensor(states.line_mask),
                       pair_mask=torch.as_tensor(states.pair_mask))
    return {k: float(v.mean()) for k, v in graph_health(torch.stack([q, 1 - q], dim=-1), prior).items()}
