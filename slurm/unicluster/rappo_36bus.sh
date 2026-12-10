#!/bin/bash

# "RAPPO on 36 Final" (Obsidian note) — BWUniCluster. RAPPO with the per-substation readout on the substation graph,
# through the same Junior -> Senior pipeline as the 36-bus graph comparison.
#
# Step 1, HPO of the Junior (40 trials, configs/rllib/pretrain_hpo_rappo36.yaml; tau annealed over the first 20 % of
# the epochs, selection/pruning afterwards):
#   slurm/unicluster/rappo_36bus.sh hpo
#     -> results/junior/rappo36_substation/ (trials, best -> best trial)
#
# Step 2, after the study has finished: best Junior retrained per seed, Senior (PPO with critic warm-up, tau and
# betas constant at the Junior's values), argmax rollouts of both on val and test:
#   slurm/unicluster/rappo_36bus.sh senior
#     -> results/senior/<EXPERIMENT_NAME>/substation/{junior_s<seed>, eval/senior_s<seed>}
#
# Environment (defaults below; everything else as in pretrain_hpo.sh / graph_comparison_36bus_senior.sh):
#   DATASET              Tutor data (default data/imitation/case36_k208_greedy_hard.npz, as the graph comparison)
#   N_WORKERS            HPO GPU workers (default 8)
#   SBATCH_TIME          Walltime per HPO worker (default 24:00:00; resubmitting resumes the study)
#   EXPERIMENT_NAME      Senior results folder (default <today>_IEEE36_rappo)
#   SEEDS                Default "0 1 2 3 4"
#   RL_DEVICES           Default "gpu": RAPPO's GPU training steps are 25-50x slower than the GCN's (benchmark_rappo36.sh)
#   SBATCH_TIME_IL       Walltime per Junior incl. rollouts (default 06:00:00)
#   SBATCH_TIME_RL_GPU   Walltime per Senior (default 47:00:00; gpu_a100_il allows 48 h)
#   DRY_RUN=1            Print the sbatch scripts instead of submitting

set -euo pipefail
USAGE="Usage: rappo_36bus.sh hpo|senior"
STEP="${1:?$USAGE}"
REPO_ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
cd "$REPO_ROOT"

case "${STEP}" in
    hpo)
        CONFIG_NAME=pretrain_hpo_rappo36 N_WORKERS="${N_WORKERS:-8}" SBATCH_TIME="${SBATCH_TIME:-24:00:00}" \
            slurm/unicluster/pretrain_hpo.sh rappo36_substation "${DATASET:-data/imitation/case36_k208_greedy_hard.npz}"
        ;;
    senior)
        PREFIX=rappo36 OBS_SPACES=substation GRAPH_MODEL=rappo_substation \
        EXPERIMENT_NAME="${EXPERIMENT_NAME:-$(date +%Y_%m_%d)_IEEE36_rappo}" \
        RL_DEVICES="${RL_DEVICES:-gpu}" SBATCH_TIME_IL="${SBATCH_TIME_IL:-06:00:00}" \
        SBATCH_TIME_RL_GPU="${SBATCH_TIME_RL_GPU:-47:00:00}" \
            slurm/unicluster/graph_comparison_36bus_senior.sh
        ;;
    *)
        echo "$USAGE" >&2
        exit 1
        ;;
esac
