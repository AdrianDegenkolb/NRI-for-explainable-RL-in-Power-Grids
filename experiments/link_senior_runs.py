"""Link the kept Senior runs of a graph comparison into the layout of `compare_survival.ipynb`.

`slurm/unicluster/graph_comparison_36bus_senior.sh` trains every Senior on CPU and GPU in parallel and
keeps the first to finish (`<obs>/eval/senior_s<seed>/trained_on.txt`); the other run is cancelled, and
crashed attempts stay behind as `senior_s<seed>_<device>_failed_ray_health`. This script links only the
kept run of each seed:

    <target>/<obs>/CustomPPO_s<seed>  ->  <experiment>/<obs>/senior_s<seed>_<device>/CustomPPO_*/

The seed is in the link name because the notebook assigns its seed labels in sorted order, and the
original trial names sort by SLURM job id.

Usage:
    python experiments/link_senior_runs.py results/senior/2026_11_11_IEEE36_graph_comparison_senior_v2 \
        results/senior/2026_11_11_IEEE36_graph_comparison_senior_v2_curves
"""
import argparse
import os
import re
import sys
from pathlib import Path


def kept_runs(experiment: Path) -> dict[str, dict[int, Path]]:
    """Map representation -> seed -> trial directory of the kept Senior run."""
    runs: dict[str, dict[int, Path]] = {}
    for obs_dir in sorted(p for p in experiment.iterdir() if (p / "eval").is_dir()):
        for marker in sorted((obs_dir / "eval").glob("senior_s*/trained_on.txt")):
            seed = int(re.fullmatch(r"senior_s(\d+)", marker.parent.name).group(1))
            device = marker.read_text().strip()
            trials = sorted((obs_dir / f"senior_s{seed}_{device}").glob("CustomPPO*/"))
            if len(trials) != 1:
                print(f"skip {obs_dir.name} s{seed}: {len(trials)} trial dirs in senior_s{seed}_{device}",
                      file=sys.stderr)
                continue
            runs.setdefault(obs_dir.name, {})[seed] = trials[0]
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", type=Path, help="results/senior/<experiment>")
    parser.add_argument("target", type=Path, help="directory to create the links in")
    args = parser.parse_args()

    runs = kept_runs(args.experiment)
    if not runs:
        sys.exit(f"no eval/senior_s*/trained_on.txt under {args.experiment}")
    for obs, seeds in runs.items():
        out = args.target / obs
        out.mkdir(parents=True, exist_ok=True)
        for seed, trial in sorted(seeds.items()):
            link = out / f"CustomPPO_s{seed}"
            source = Path(os.path.relpath(trial.resolve(), out.resolve()))
            if link.is_symlink():
                link.unlink()
            link.symlink_to(source, target_is_directory=True)
        print(f"{obs}: seeds {sorted(seeds)}")


if __name__ == "__main__":
    main()
