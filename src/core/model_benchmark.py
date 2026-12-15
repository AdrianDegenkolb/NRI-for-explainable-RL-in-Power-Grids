"""
Compute cost of a policy network: timed training steps and single-observation inference.

Used by experiments/benchmark_rappo36.py to estimate Junior epochs (training steps on imitation batches),
PPO updates (training steps on minibatches) and RL sampling (one observation per forward pass on a CPU
rollout worker) before launching a study on the cluster.

"Cold" passes run on a fresh model, "warm" passes repeat the same batches. They differ only for models that
cache per-topology data (the RAPPO encoder's shortest paths, `rarl.nn.encoder.cacher.GraphDataCache`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2

from grid2op_env.observation_converter import EDGE_INDEX, EDGE_MASK

ObsBatch = dict[str, torch.Tensor]
# Extra loss of a model's training step (e.g. the RAPPO KL term), computed after its forward pass.
ExtraLoss = Callable[[TorchModelV2, ObsBatch], torch.Tensor]


@dataclass
class TimingResult:
    """Wall-clock times of one benchmark pass.

    Attributes:
        model: Model label.
        mode: "train_step" (forward + backward + optimizer step) or "inference" (forward, no grad).
        device: Torch device.
        batch_size: Observations per forward pass.
        cache: "cold" (fresh model) or "warm" (same batches again).
        ms: Time per forward pass, one entry per pass [n_passes].
        breakdown_ms: Mean of the model's own sub-timings (`model._timings`), if it records them.
        peak_memory_mb: Peak CUDA memory of the pass, None on CPU.
        cache_entries: Topologies in the encoder's shortest-path cache after the pass, None without cache.
    """

    model: str
    mode: str
    device: str
    batch_size: int
    cache: str
    ms: list[float]
    breakdown_ms: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float | None = None
    cache_entries: int | None = None

    @property
    def median_ms(self) -> float:
        """Median time per forward pass in ms."""
        return float(np.median(self.ms))


def make_batches(obs: dict[str, np.ndarray], target: np.ndarray, batch_size: int, n_batches: int,
                 seed: int) -> list[tuple[ObsBatch, torch.Tensor]]:
    """Random disjoint batches of converted observations and their policy targets.

    Args:
        obs: Converted observations, key -> [n, ...] (int32 arrays are cast to int64 like the imitation loader).
        target: Policy targets [n, n_actions].
        batch_size: Observations per batch.
        n_batches: Number of batches; capped at n // batch_size.
        seed: Seed of the permutation.

    Returns:
        List of `(obs_batch, target_batch)`, tensors on CPU.
    """
    n = len(target)
    order = np.random.default_rng(seed).permutation(n)
    n_batches = min(n_batches, n // batch_size)
    batches = []
    for b in range(n_batches):
        idx = order[b * batch_size:(b + 1) * batch_size]
        obs_batch = {k: torch.from_numpy(v[idx]).long() if v.dtype == np.int32 else torch.from_numpy(v[idx])
                     for k, v in obs.items()}
        batches.append((obs_batch, torch.from_numpy(target[idx])))
    return batches


def count_unique_topologies(obs: dict[str, np.ndarray]) -> int:
    """Number of distinct edge sets (edge_index restricted to edge_mask) among the observations."""
    keys = {obs[EDGE_INDEX][i][:, obs[EDGE_MASK][i].astype(bool)].tobytes() for i in range(len(obs[EDGE_MASK]))}
    return len(keys)


def encoder_cache_entries(model: TorchModelV2) -> int | None:
    """Topologies cached by the RAPPO encoder, None for models without an encoder."""
    ragnn = getattr(model, "ragnn", None)
    return None if ragnn is None else len(ragnn.encoder._cache._cache)


def _to(batch: ObsBatch, device: torch.device) -> ObsBatch:
    """Move every tensor of an observation batch to `device`."""
    return {k: v.to(device) for k, v in batch.items()}


def _sync(device: torch.device) -> None:
    """Wait for queued CUDA work so wall-clock times are complete."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _mean_breakdown(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean per key over the sub-timings of all passes."""
    keys = set().union(*rows) if rows else set()
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in sorted(keys)}


def _start_pass(device: torch.device) -> None:
    """Reset the CUDA peak-memory counter before a pass."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_mb(device: torch.device) -> float | None:
    """Peak CUDA memory since `_start_pass` in MB, None on CPU."""
    return torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None


def time_train_steps(model: TorchModelV2, batches: list[tuple[ObsBatch, torch.Tensor]], device: torch.device,
                     label: str, cache: str, extra_loss: ExtraLoss | None = None) -> TimingResult:
    """Time forward + backward + AdamW step per batch (cross-entropy on the policy, MSE on the value).

    The value head is included because the Senior's PPO loss trains it too. The model stays in train mode,
    so a RAPPO encoder draws hard Gumbel samples as in the PPO loss.

    Args:
        model: Policy network, already on `device`.
        batches: As from `make_batches`.
        device: Torch device of the model.
        label: Model label for the result.
        cache: "cold" or "warm", recorded in the result.
        extra_loss: Added to the loss after the forward pass (e.g. the RAPPO KL term).

    Returns:
        Times per batch.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    times, breakdowns = [], []
    _start_pass(device)
    for obs, target in batches:
        obs, target = _to(obs, device), target.to(device)
        _sync(device)
        t0 = time.perf_counter()
        logits, _ = model.forward({"obs": obs}, [], None)
        loss = -(target * torch.log_softmax(logits, dim=-1)).sum(-1).mean() + model.value_function().pow(2).mean()
        if extra_loss is not None:
            loss = loss + extra_loss(model, obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
        breakdowns.append(dict(getattr(model, "_timings", {})))
    return TimingResult(label, "train_step", str(device), len(batches[0][1]), cache, times,
                        _mean_breakdown(breakdowns), _peak_memory_mb(device), encoder_cache_entries(model))


@torch.no_grad()
def time_inference(model: TorchModelV2, observations: list[ObsBatch], device: torch.device, label: str,
                   cache: str) -> TimingResult:
    """Time one forward pass per observation batch (batch size 1 = one RL sampling step).

    Args:
        model: Policy network, already on `device`.
        observations: Observation batches, e.g. single observations from `make_batches(..., batch_size=1)`.
        device: Torch device of the model.
        label: Model label for the result.
        cache: "cold" or "warm", recorded in the result.

    Returns:
        Times per forward pass.
    """
    model.eval()
    times, breakdowns = [], []
    _start_pass(device)
    for obs in observations:
        obs = _to(obs, device)
        _sync(device)
        t0 = time.perf_counter()
        model.forward({"obs": obs}, [], None)
        model.value_function()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
        breakdowns.append(dict(getattr(model, "_timings", {})))
    return TimingResult(label, "inference", str(device), len(next(iter(observations[0].values()))), cache, times,
                        _mean_breakdown(breakdowns), _peak_memory_mb(device), encoder_cache_entries(model))
