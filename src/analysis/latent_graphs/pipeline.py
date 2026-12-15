"""
All per-model computations of the latent-graph analysis of one RAPPO Senior experiment (results/senior/<experiment>/
substation, written by slurm/unicluster/rappo_36bus.sh senior), for experiments/rappo36_analysis.py.

Output, in <experiment>/substation/latent_graphs/ (existing files are skipped, so reruns resume):
    states_<split>.npz                       fixed state sets (`states.StateSet`)
    records/<model>_s<seed>_<split>.npz      `recording.GraphRecord` of junior, senior, untrained (and gnn) models
    mean_graphs/<model>_s<seed>.npy          mean graph over the val states (ablation and IG baseline)
    ig/<model>_s<seed>_<split>_<baseline>.npz         `integrated_gradients.IGResult`
    ablation/<model>_s<seed>_<split>_<kind>.npz       policies with the graph replaced (key `policy`)

Models: Juniors `junior_s<seed>/`, Seniors `eval/senior_s<seed>/` (exported), untrained networks of the Junior's
config (one per Junior seed), and optionally the Substation GNN Seniors of the graph comparison (policy only).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig

from analysis.latent_graphs.graph_ablation import ABLATIONS, ablated_policies, mean_graph
from analysis.latent_graphs.integrated_gradients import BASELINES, integrated_gradients
from analysis.latent_graphs.recording import GraphRecord, load_model, load_run_config, record, untrained_model
from analysis.latent_graphs.states import StateSet, build_state_set
from core.rllib_config import build_env_config
from imitation.pretrain_run import converter_observation_space

logger = logging.getLogger(__name__)

SPLITS = ("val", "test")
UNTRAINED_SEED_OFFSET = 1000  # untrained networks use seed + offset, so they differ from every trained seed's init


@dataclass
class ModelRun:
    """One model of the analysis.

    Attributes:
        kind: "junior", "senior", "untrained" or "gnn".
        seed: Seed of the run.
        run_dir: Run dir with policy_weights.pt and config.yaml (for untrained models: the Junior whose config
            is used).
    """

    kind: str
    seed: int
    run_dir: Path

    @property
    def name(self) -> str:
        """File stem of the model, e.g. senior_s3."""
        return f"{self.kind}_s{self.seed}"

    @property
    def relation_aware(self) -> bool:
        """Whether the model has a latent graph."""
        return self.kind != "gnn"


def seeds_in(directory: Path, prefix: str) -> dict[int, Path]:
    """Run dirs `<prefix><seed>` that contain trained weights, by seed."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    runs = {}
    for path in sorted(Path(directory).glob(f"{prefix}*")):
        match = pattern.match(path.name)
        if match and (path / "policy_weights.pt").exists():
            runs[int(match.group(1))] = path
    return runs


def discover_models(experiment_dir: Path, gnn_dir: Path | None = None) -> list[ModelRun]:
    """Juniors, Seniors, untrained references and optional GNN Seniors of an experiment's representation dir.

    Args:
        experiment_dir: results/senior/<experiment>/substation.
        gnn_dir: results/senior/<graph comparison>/substation, for the GNN Seniors' action agreement (optional).
    """
    juniors = seeds_in(experiment_dir, "junior_s")
    models = [ModelRun("junior", s, p) for s, p in juniors.items()]
    models += [ModelRun("senior", s, p) for s, p in seeds_in(experiment_dir / "eval", "senior_s").items()]
    models += [ModelRun("untrained", s, p) for s, p in juniors.items()]
    if gnn_dir is not None:
        models += [ModelRun("gnn", s, p) for s, p in seeds_in(Path(gnn_dir) / "eval", "senior_s").items()]
    return models


@dataclass
class AnalysisPaths:
    """File layout of the analysis outputs (see module docstring)."""

    root: Path

    def states(self, split: str) -> Path:
        return self.root / f"states_{split}.npz"

    def record(self, model: ModelRun, split: str) -> Path:
        return self.root / "records" / f"{model.name}_{split}.npz"

    def mean_graph(self, model: ModelRun) -> Path:
        return self.root / "mean_graphs" / f"{model.name}.npy"

    def ig(self, model: ModelRun, split: str, baseline: str) -> Path:
        return self.root / "ig" / f"{model.name}_{split}_{baseline}.npz"

    def ablation(self, model: ModelRun, split: str, kind: str) -> Path:
        return self.root / "ablation" / f"{model.name}_{split}_{kind}.npz"


def env_config_of(cfg: DictConfig, chronics_dir: str | None) -> dict:
    """Env config of a run's train split, optionally reading the chronics from `chronics_dir`."""
    env_config = build_env_config(cfg, "train")
    if chronics_dir:
        env_config["chronics_dir"] = chronics_dir
    return env_config


class ModelLoader:
    """Builds the models of the analysis, caching observation spaces per observation-space config."""

    def __init__(self, n_actions: int, device: torch.device, chronics_dir: str | None):
        self.n_actions, self.device, self.chronics_dir = n_actions, device, chronics_dir
        self._spaces: dict[str, object] = {}

    def obs_space(self, cfg: DictConfig):
        """The converter's observation space for a run config."""
        key = str(cfg.obs_space)
        if key not in self._spaces:
            self._spaces[key] = converter_observation_space(env_config_of(cfg, self.chronics_dir))
        return self._spaces[key]

    def load(self, model: ModelRun) -> torch.nn.Module:
        """The network of a model run (untrained: fresh init of the Junior's config)."""
        cfg = load_run_config(model.run_dir)
        if model.kind == "untrained":
            return untrained_model(cfg, self.obs_space(cfg), self.n_actions, model.seed + UNTRAINED_SEED_OFFSET,
                                   self.device)
        return load_model(model.run_dir, self.obs_space(cfg), self.n_actions, self.device)


def build_states(paths: AnalysisPaths, junior_dir: Path, n_states: int, chronics_dir: str | None) -> None:
    """Write the val and test state sets (once; all models share them)."""
    cfg = load_run_config(junior_dir)
    for split in SPLITS:
        if not paths.states(split).exists():
            build_state_set(cfg, env_config_of(cfg, chronics_dir), split, n_states).save(paths.states(split))
            logger.info(f"Wrote {paths.states(split)}")


def analyse_model(model: ModelRun, net: torch.nn.Module, states: dict[str, StateSet], paths: AnalysisPaths,
                  device: torch.device) -> None:
    """Record, mean graph, IG and ablations of one model on both state sets (missing outputs only)."""
    for split in SPLITS:
        if not paths.record(model, split).exists():
            n_samples = 20 if model.kind in ("junior", "senior") else 0
            record(net, states[split], device, n_samples=n_samples).save(paths.record(model, split))
    if model.kind not in ("junior", "senior"):
        return
    if not paths.mean_graph(model).exists():
        paths.mean_graph(model).parent.mkdir(parents=True, exist_ok=True)
        val = GraphRecord.load(paths.record(model, "val"))
        np.save(paths.mean_graph(model), mean_graph(val.edge_probs, states["val"].pair_mask))
    mean_q = np.load(paths.mean_graph(model))
    for split in SPLITS:
        for baseline in BASELINES:
            out = paths.ig(model, split, baseline)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                integrated_gradients(net, states[split], baseline, device, mean_q=mean_q).save(out)
        for kind in ABLATIONS:
            out = paths.ablation(model, split, kind)
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, policy=ablated_policies(net, states[split], kind, device, mean_q=mean_q))


def run_analysis(experiment_dir: Path, n_states: int, device: torch.device, chronics_dir: str | None = None,
                 gnn_dir: Path | None = None) -> AnalysisPaths:
    """All per-model computations of one experiment (see module docstring).

    Args:
        experiment_dir: results/senior/<experiment>/substation.
        n_states: Size of each state set.
        device: Torch device.
        chronics_dir: Directory holding the Grid2Op envs (e.g. a node-local copy); default: the run config's.
        gnn_dir: Optional GNN Senior dir for the action-agreement context.

    Returns:
        The output layout.
    """
    models = discover_models(Path(experiment_dir), gnn_dir)
    juniors = [m for m in models if m.kind == "junior"]
    if not juniors:
        raise FileNotFoundError(f"No trained junior_s<seed> in {experiment_dir}")
    paths = AnalysisPaths(Path(experiment_dir) / "latent_graphs")
    build_states(paths, juniors[0].run_dir, n_states, chronics_dir)
    states = {split: StateSet.load(paths.states(split)) for split in SPLITS}
    loader = ModelLoader(states["val"].max_rho.shape[1], device, chronics_dir)
    for model in models:
        logger.info(f"Analysing {model.name} ({model.run_dir})")
        analyse_model(model, loader.load(model), states, paths, device)
    return paths
