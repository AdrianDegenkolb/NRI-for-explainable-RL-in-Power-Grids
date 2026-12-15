"""
Fixed state sets: Tutor val/test states that every model sees identically ("RAPPO on 36 Final", section 2).

A state set holds the converted observations (the Junior's observation converter), the per-state prior of the
latent graph and everything the analyses need per state: chronic (for the chronic bootstrap), the Tutor's
action, the simulated max rho of every action (regret), and the covariates of the agreement analysis (max rho of
do-nothing, entropy of the Tutor's soft label, distance of the topology from the reference topology).

Pairs are ordered as in `rarl.graph.fully_connected_edge_index` over the N node slots (E = N(N-1)), like the
model's posterior. `pair_mask` marks pairs of real nodes, `line_mask` pairs connected by a line in that state.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torch import Tensor

from grid2op_env.observation_converter import EDGE_INDEX, EDGE_MASK, NODE_MASK, NODES
from grid2op_env.utils import make_g2op_env
from imitation.dataset import ImitationData, load_split, soft_targets, split_indices
from imitation.pretrain import valid_rho
from imitation.torch_dataset import convert_observations
from rarl.prior import batched_prior, resolve_node_mask

logger = logging.getLogger(__name__)

OBS_PREFIX = "obs/"
SOFT_LABEL_TEMPERATURE = 0.01  # rho units, as the soft Tutor datasets (case36_k208_greedy_soft_t0.01)


@dataclass
class PriorSettings:
    """Prior of the latent graph (`relation_awareness.prior` of the RAPPO config).

    Attributes:
        prob_line_edge: p1, existence probability of line pairs.
        kappa: Extra edges the prior expects, as a fraction of the line pairs.
        num_edge_types: K (last type = no edge).
    """

    prob_line_edge: float
    kappa: float
    num_edge_types: int = 2

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "PriorSettings":
        """Settings of a RAPPO run config (`cfg.relation_awareness`)."""
        ra = cfg.relation_awareness
        return cls(ra.prior.prior_prob_for_graph_edge, ra.prior.temperature, ra.latent_space.num_edge_types)


@dataclass
class StateSet:
    """Fixed states with their prior and per-state data (n states, E pairs, A actions).

    Attributes:
        obs: Converted observations, one array [n, ...] per observation key.
        chronic: Chronic name [n].
        step: Step within the chronic [n].
        dataset_index: Row in the imitation dataset [n].
        tutor_action: The Tutor's executed action [n] (argmax of the dataset's target).
        max_rho: Simulated max rho [n, A], inf where invalid.
        tutor_entropy: Entropy (nats) of the Tutor's soft label [n] (`SOFT_LABEL_TEMPERATURE`).
        topology_distance: Connected elements not on busbar 1 [n].
        prior: Prior existence probability [n, E].
        line_mask: Pairs connected by a line [n, E].
        pair_mask: Pairs of real nodes [n, E].
    """

    obs: dict[str, np.ndarray]
    chronic: np.ndarray
    step: np.ndarray
    dataset_index: np.ndarray
    tutor_action: np.ndarray
    max_rho: np.ndarray
    tutor_entropy: np.ndarray
    topology_distance: np.ndarray
    prior: np.ndarray
    line_mask: np.ndarray
    pair_mask: np.ndarray

    def __len__(self) -> int:
        return len(self.chronic)

    @property
    def latent_mask(self) -> np.ndarray:
        """Pairs of real nodes not connected by a line [n, E]."""
        return self.pair_mask & ~self.line_mask

    @property
    def rho_do_nothing(self) -> np.ndarray:
        """Simulated max rho of do-nothing [n] (inf if invalid)."""
        return self.max_rho[:, 0]

    def torch_obs(self, index: np.ndarray, device: torch.device | str = "cpu") -> dict[str, Tensor]:
        """Observations of the states `index` as a model input batch (int arrays as long)."""
        return {k: torch.as_tensor(v[index]).to(device).long() if np.issubdtype(v.dtype, np.integer)
                else torch.as_tensor(v[index]).to(device) for k, v in self.obs.items()}

    def save(self, path: Path) -> None:
        """Write the set as one .npz (observations prefixed with `OBS_PREFIX`)."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "obs"}
        arrays.update({OBS_PREFIX + k: v for k, v in self.obs.items()})
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "StateSet":
        """Read a set written by `save`."""
        with np.load(path) as data:
            obs = {k[len(OBS_PREFIX):]: data[k] for k in data.files if k.startswith(OBS_PREFIX)}
            rest = {k: data[k] for k in data.files if not k.startswith(OBS_PREFIX)}
        return cls(obs=obs, **rest)


def select_states(chronic: np.ndarray, n_max: int) -> np.ndarray:
    """Positions of at most `n_max` states, spread over the chronics.

    Every chronic gets a share proportional to its number of states (at least one), taken at equally
    spaced positions, so the set keeps the split's distribution over chronics and over time.

    Args:
        chronic: Chronic of every candidate state [m], in dataset order.
        n_max: Size of the set.

    Returns:
        Sorted positions into `chronic`.
    """
    if len(chronic) <= n_max:
        return np.arange(len(chronic))
    names, counts = np.unique(chronic, return_counts=True)
    picked = []
    for name, count in zip(names, counts):
        positions = np.flatnonzero(chronic == name)
        k = max(1, int(round(n_max * count / len(chronic))))
        picked.append(positions[np.linspace(0, count - 1, min(k, count)).round().astype(int)])
    return np.sort(np.unique(np.concatenate(picked)))


def entropy(p: np.ndarray) -> np.ndarray:
    """Entropy (nats) of distributions [n, A], with 0 log 0 = 0."""
    return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(axis=1)


def topology_distances(obs_vect: np.ndarray, env_config: dict[str, Any]) -> np.ndarray:
    """Connected elements not on busbar 1 [n], from `obs.to_vect()` rows [n, obs_dim]."""
    env = make_g2op_env(env_config)
    try:
        return np.array([int((env.observation_space.from_vect(row).topo_vect == 2).sum()) for row in obs_vect])
    finally:
        env.close()


def compute_prior(obs: dict[str, np.ndarray], settings: PriorSettings, batch_size: int = 512) -> tuple[np.ndarray, ...]:
    """Per-state prior of converted observations.

    Returns:
        `(prior, line_mask, pair_mask)`: existence probability [n, E] (float32) and the masks [n, E].
    """
    parts: list[tuple[np.ndarray, ...]] = []
    n = len(obs[NODES])
    for start in range(0, n, batch_size):
        index = np.arange(start, min(start + batch_size, n))
        nodes = torch.as_tensor(obs[NODES][index])
        node_mask = resolve_node_mask(torch.as_tensor(obs[NODE_MASK][index]) if NODE_MASK in obs else None,
                                      *nodes.shape[:2], nodes.device)
        prior = batched_prior(torch.as_tensor(obs[EDGE_INDEX][index]).long(), torch.as_tensor(obs[EDGE_MASK][index]),
                              node_mask, settings.prob_line_edge, settings.kappa, settings.num_edge_types)
        parts.append((prior.prior[..., :-1].sum(-1).float().numpy(), prior.line_mask.numpy(), prior.pair_mask.numpy()))
    return tuple(np.concatenate(p) for p in zip(*parts))


def build_state_set(cfg: DictConfig, env_config: dict[str, Any], split: str, n_max: int) -> StateSet:
    """Fixed state set of one split of the Junior's evaluation dataset.

    Observations are converted like the Junior's (`imitation.torch_dataset.convert_observations`), with the
    converter's running normalizer warmed up on states of the set itself.

    Args:
        cfg: Config of a RAPPO Junior run (`imitation`, `relation_awareness`, `experiment.seed`).
        env_config: Env config of the train split (`core.rllib_config.build_env_config`).
        split: "val" or "test" (chronic split of `imitation.split`).
        n_max: Size of the set.

    Returns:
        The state set.
    """
    im = cfg.imitation
    data = ImitationData.load(Path(im.eval_dataset or im.dataset))
    if data.max_rho is None:
        raise ValueError("The state set needs a greedy-Tutor dataset with simulated max rho")
    candidates = split_indices(data.chronic, load_split(Path(im.split)), split)
    index = candidates[select_states(data.chronic[candidates], n_max)]
    logger.info(f"{split}: {len(index)} of {len(candidates)} states from {len(np.unique(data.chronic[index]))} chronics")

    obs = convert_observations(data.obs[index], env_config, im.warmup_states, cfg.experiment.seed)
    prior, line_mask, pair_mask = compute_prior(obs, PriorSettings.from_config(cfg))
    valid = data.action_mask[index]
    rho = valid_rho(torch.as_tensor(data.max_rho[index]), torch.as_tensor(valid)).numpy()
    soft = soft_targets(data.max_rho[index], valid, SOFT_LABEL_TEMPERATURE)
    return StateSet(
        obs=obs, chronic=data.chronic[index], step=data.step[index], dataset_index=index,
        tutor_action=data.policy_target[index].argmax(axis=1), max_rho=rho, tutor_entropy=entropy(soft),
        topology_distance=topology_distances(data.obs[index], env_config),
        prior=prior, line_mask=line_mask, pair_mask=pair_mask,
    )
