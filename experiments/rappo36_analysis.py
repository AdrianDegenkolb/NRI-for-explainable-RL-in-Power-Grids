"""
Latent-graph analysis of a RAPPO Senior experiment ("RAPPO on 36 Final", sections 1-4): fixed Tutor state sets,
recordings of every Junior, Senior and untrained network, integrated gradients and graph ablations
(`analysis.latent_graphs.pipeline`). experiments/rappo36_results.ipynb computes the metrics from the outputs.
Survival under graph ablations comes from rollouts (slurm/unicluster/rappo36_analysis.sh).

Example:
    PYTHONPATH=$(pwd)/src python experiments/rappo36_analysis.py \\
        --experiment-dir results/senior/2026_12_20_IEEE36_rappo/substation \\
        --gnn-dir results/senior/2026_11_11_IEEE36_graph_comparison_senior_v2/substation --device cuda
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis.latent_graphs.pipeline import run_analysis  # noqa: E402
from core.rllib_config import register_custom_models  # noqa: E402

N_STATES = 3000


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-dir", required=True, help="results/senior/<experiment>/substation")
    parser.add_argument("--gnn-dir", default=None, help="Substation GNN Seniors (results/senior/<experiment>/substation)")
    parser.add_argument("--n-states", type=int, default=N_STATES, help="States per split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chronics-dir", default=None, help="Directory holding the Grid2Op envs (node-local copy)")
    return parser


def main(args: argparse.Namespace) -> None:
    """Run all per-model computations of the experiment."""
    register_custom_models()
    paths = run_analysis(Path(args.experiment_dir), args.n_states, torch.device(args.device), args.chronics_dir,
                         Path(args.gnn_dir) if args.gnn_dir else None)
    print(f"Wrote the analysis to {paths.root}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main(build_parser().parse_args())
