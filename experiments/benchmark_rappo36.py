"""
Phase 0 of the Obsidian note "RAPPO on 36 Final": compute cost of RAPPO vs the Substation GCN on the 36-bus grid.

Both models see the same converted Tutor states (substation graph, Complete node features) and are timed with
`core.model_benchmark`:
  - Junior / PPO update: forward + backward + optimizer step per batch, for every --batch-sizes entry, on every
    --devices entry (cold = fresh model, warm = same batches again; RAPPO includes its KL term).
  - RL sampling: one observation per forward pass on CPU with 1 thread, as on a rollout worker.
RAPPO = the current RAPPO model (model=ragnn, relation_awareness=default) with the GCN baseline's GNN and head
sizes. It has no node mask and no substation readout yet, so its encoder covers all node slots (incl. padding):
an upper bound for the planned model.

Estimates (printed and stored): Junior epoch = train-split size / batch size x median warm step; PPO update
= num_sgd_iter x train_batch_size / sgd_minibatch_size x median step at sgd_minibatch_size (cold: new states).
Multiply the RAPPO/GCN ratio with the measured GCN Junior and Senior run times for the study's walltime.

Usage (L2RPN env, from the repo root; on the cluster via slurm/unicluster/benchmark_rappo36.sh):
    PYTHONPATH=$(pwd)/src python experiments/benchmark_rappo36.py --devices cuda cpu --out results/benchmark/rappo36.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict

from core.model_benchmark import (ExtraLoss, TimingResult, count_unique_topologies, make_batches, time_inference,
                                  time_train_steps)
from core.rllib_config import build_env_config, register_custom_models
from grid2op_env.observation_converter import EDGE_INDEX, EDGE_MASK, NODES
from imitation.dataset import ImitationData, load_split, split_indices
from imitation.pretrain_run import build_model, converter_observation_space
from imitation.torch_dataset import convert_observations
from rarl import compute_ra_kl_loss, fully_connected_edge_index, get_prior_tensor
from rarl.prior import get_priors

logger = logging.getLogger(__name__)
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "rllib"


def parse_args() -> argparse.Namespace:
    """Command-line arguments (see module docstring)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-config", type=Path, default=Path("results/junior/graph36_substation/best/config.yaml"),
                   help="Config of the best Substation GCN Junior (HPO); defines data, obs space and GNN sizes")
    p.add_argument("--dataset", type=Path, default=None, help="Imitation dataset (default: the config's)")
    p.add_argument("--split", type=Path, default=None, help="Chronic split file (default: the config's)")
    p.add_argument("--chronics-dir", type=str, default=None, help="Grid2Op chronics (default: the config's)")
    p.add_argument("--n-states", type=int, default=4096, help="Train-split states to convert and time on")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--n-batches", type=int, default=10, help="Timed batches per batch size and cache state")
    p.add_argument("--n-inference", type=int, default=200, help="Single observations timed for RL sampling")
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    p.add_argument("--cpu-threads", type=int, default=8, help="Torch threads for CPU training steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/benchmark/rappo36.json"))
    return p.parse_args()


def load_baseline_config(path: Path, dataset: Path | None, split: Path | None, chronics_dir: str | None) -> DictConfig:
    """The GCN Junior's config with optional dataset, split and chronics overrides."""
    cfg = OmegaConf.load(path)
    with open_dict(cfg):
        if dataset is not None:
            cfg.imitation.dataset = str(dataset)
        if split is not None:
            cfg.imitation.split = str(split)
        if chronics_dir is not None:
            cfg.env.chronics_dir = chronics_dir
    return cfg


def rappo_config(baseline: DictConfig) -> DictConfig:
    """Baseline config with the RAPPO model and relation_awareness, GNN and head sizes taken from the baseline."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        composed = compose("pretrain_hpo_graph36", overrides=["model=ragnn", "relation_awareness=default"])
    cfg = copy.deepcopy(baseline)
    with open_dict(cfg):
        cfg.model = composed.model
        cfg.model.gnn.edge_probs_path = None  # unused; avoids the ${hydra:...} interpolation outside a Hydra run
        cfg.relation_awareness = composed.relation_awareness
        for key in ("hidden_dim", "num_layers", "out_dim", "residual", "conv_type"):
            cfg.model.gnn[key] = baseline.model.gnn[key]
        cfg.model.gnn.dropout_prob = 0.0
        cfg.model.fcnet_hiddens = list(baseline.model.fcnet_hiddens)
        cfg.model.post_fcnet_hiddens = list(baseline.model.post_fcnet_hiddens)
    return cfg


def sample_train_states(cfg: DictConfig, n_states: int, seed: int) -> tuple[ImitationData, np.ndarray, int]:
    """Load the dataset and draw `n_states` random train-split states.

    Returns:
        `(data, indices, n_train)`: the dataset, sorted indices of the drawn states and the train-split size.
    """
    data = ImitationData.load(Path(cfg.imitation.dataset))
    train_idx = split_indices(data.chronic, load_split(Path(cfg.imitation.split)), "train")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(train_idx, size=min(n_states, len(train_idx)), replace=False))
    return data, idx, len(train_idx)


def make_kl_loss(cfg: DictConfig) -> ExtraLoss:
    """RAPPO's KL term against the static prior, as `rarl_rllib.common.apply_ra_kl_loss` computes it."""
    ra = cfg.relation_awareness
    cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}  # device -> (prior, graph-edge mask)

    def kl_loss(model: Any, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """KL(posterior || prior) weighted by the config's betas."""
        device = obs[NODES].device
        if device not in cache:
            n_nodes = obs[NODES].shape[1]
            all_edges = fully_connected_edge_index(n_nodes)
            graph_edges = obs[EDGE_INDEX][0][:, obs[EDGE_MASK][0].bool()].cpu()
            g_prior, ng_prior = get_priors(ra.prior.prior_prob_for_graph_edge, graph_edges.shape[1],
                                           all_edges.shape[1] - graph_edges.shape[1], ra.prior.temperature)
            prior, mask = get_prior_tensor(graph_edges, all_edges, g_prior, ng_prior,
                                           ra.latent_space.num_edge_types, return_mask=True)
            cache[device] = (prior.to(device), mask.to(device))
        prior, mask = cache[device]
        posterior = model.get_posterior()
        batch_size = posterior.shape[0]
        loss, _ = compute_ra_kl_loss(posterior, prior.expand(batch_size, -1, -1), mask.expand(batch_size, -1),
                                     ra.loss.beta_graph_edges, ra.loss.beta_non_graph_edges)
        return loss

    return kl_loss


def benchmark_training(label: str, cfg: DictConfig, obs_space: Any, n_actions: int, batches_by_size: dict,
                       device: torch.device, extra_loss: ExtraLoss | None) -> list[TimingResult]:
    """Cold and warm training steps of a fresh model per batch size on `device`."""
    results = []
    for batch_size, batches in batches_by_size.items():
        torch.manual_seed(0)
        model = build_model(cfg, obs_space, n_actions).to(device)
        for cache in ("cold", "warm"):
            results.append(time_train_steps(model, batches, device, label, cache, extra_loss))
            logger.info(f"{label} train {device} bs={batch_size} {cache}: {results[-1].median_ms:.1f} ms")
        del model
    return results


def benchmark_sampling(label: str, cfg: DictConfig, obs_space: Any, n_actions: int,
                       single_obs: list) -> list[TimingResult]:
    """Cold and warm single-observation forward passes on CPU with one thread (one RL rollout worker)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        model = build_model(cfg, obs_space, n_actions)
        results = [time_inference(model, single_obs, torch.device("cpu"), label, cache) for cache in ("cold", "warm")]
    finally:
        torch.set_num_threads(threads)
    for r in results:
        logger.info(f"{label} sampling cpu {r.cache}: {r.median_ms:.2f} ms")
    return results


def estimates(results: list[TimingResult], n_train: int, training_cfg: DictConfig) -> list[dict[str, Any]]:
    """Junior epoch and PPO update times per model and device (see module docstring)."""
    minibatch = training_cfg.sgd_minibatch_size
    steps_per_update = training_cfg.num_sgd_iter * training_cfg.train_batch_size / minibatch
    rows = []
    for r in results:
        if r.mode != "train_step":
            continue
        row = {"model": r.model, "device": r.device, "batch_size": r.batch_size, "cache": r.cache,
               "junior_epoch_s": n_train / r.batch_size * r.median_ms / 1000}
        if r.batch_size == minibatch:
            row["ppo_update_s"] = steps_per_update * r.median_ms / 1000
        rows.append(row)
    return rows


def print_summary(results: list[TimingResult], rows: list[dict[str, Any]]) -> None:
    """Table of median times and estimates."""
    print(f"\n{'model':8} {'mode':10} {'device':6} {'bs':>4} {'cache':5} {'median ms':>10} {'peak MB':>8} "
          f"{'cache n':>7}  breakdown (ms)")
    for r in results:
        peak = f"{r.peak_memory_mb:.0f}" if r.peak_memory_mb is not None else "-"
        entries = r.cache_entries if r.cache_entries is not None else "-"
        parts = ", ".join(f"{k}={v:.1f}" for k, v in r.breakdown_ms.items() if k.endswith("_ms"))
        print(f"{r.model:8} {r.mode:10} {r.device:6} {r.batch_size:>4} {r.cache:5} {r.median_ms:>10.2f} "
              f"{peak:>8} {entries!s:>7}  {parts}")
    print(f"\n{'model':8} {'device':6} {'bs':>4} {'cache':5} {'junior epoch s':>14} {'ppo update s':>12}")
    for row in rows:
        ppo = f"{row['ppo_update_s']:.1f}" if "ppo_update_s" in row else "-"
        print(f"{row['model']:8} {row['device']:6} {row['batch_size']:>4} {row['cache']:5} "
              f"{row['junior_epoch_s']:>14.1f} {ppo:>12}")


def main(args: argparse.Namespace) -> None:
    """Convert the states, time both models and write the JSON results."""
    register_custom_models()
    baseline = load_baseline_config(args.baseline_config, args.dataset, args.split, args.chronics_dir)
    rappo = rappo_config(baseline)
    models = {"gcn": (baseline, None), "rappo": (rappo, make_kl_loss(rappo))}

    env_config = build_env_config(baseline, "train")
    data, idx, n_train = sample_train_states(baseline, args.n_states, args.seed)
    obs = convert_observations(data.obs[idx], env_config, warmup=min(1000, len(idx)), seed=args.seed)
    target = data.policy_target[idx]
    obs_space = converter_observation_space(env_config)
    n_actions = target.shape[1]
    n_topologies = count_unique_topologies(obs)
    logger.info(f"{len(idx)} states, {n_topologies} distinct topologies, train split {n_train}")

    batches_by_size = {bs: make_batches(obs, target, bs, args.n_batches, args.seed) for bs in args.batch_sizes}
    single_obs = [b for b, _ in make_batches(obs, target, 1, args.n_inference, args.seed + 1)]

    results: list[TimingResult] = []
    for name, (cfg, extra_loss) in models.items():
        for device_name in args.devices:
            if device_name == "cuda" and not torch.cuda.is_available():
                logger.warning("CUDA not available, skipping")
                continue
            if device_name == "cpu":
                torch.set_num_threads(args.cpu_threads)
            results += benchmark_training(name, cfg, obs_space, n_actions, batches_by_size,
                                          torch.device(device_name), extra_loss)
        results += benchmark_sampling(name, cfg, obs_space, n_actions, single_obs)

    rows = estimates(results, n_train, baseline.training)
    print_summary(results, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "n_states": len(idx), "n_topologies": n_topologies, "n_train": n_train,
        "n_node_slots": int(obs[NODES].shape[1]),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "results": [asdict(r) for r in results], "estimates": rows,
    }, indent=1))
    logger.info(f"Wrote {args.out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("pandapower").setLevel(logging.WARNING)
    main(parse_args())
