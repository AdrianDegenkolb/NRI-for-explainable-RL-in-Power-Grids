#!/bin/bash

# Do-nothing reference on all 2593 chronics of l2rpn_wcci_2020_train (the chronics the 36-bus RL agents train on),
# as a CPU SLURM array via imitation_rollout_array.sh — BWUniCluster.
#
# Reference for the training ("batch") curves of RL runs; the val/test references are in
# results/senior/2026_10_26_IEEE36_senior/eval/do_nothing/rollout/. Every chronic is seeded with
# chronic_seed(--seed, chronic) like those rollouts, while RL training envs draw their own seeds, so the
# comparison holds for the mean, not chronic by chronic.
# One do-nothing chronic takes ~6 s plus ~45 s start-up per task: 32 tasks of ~81 chronics take ~15 min each.
#
# Output: <OUT_DIR>/episodes_trainenv_<task>.csv (agent, chronic, seed, steps_survived, max_step, survived, ...)
#
# Usage:
#   slurm/unicluster/do_nothing_trainenv36.sh
#
# Environment:
#   RUN_DIR       Run whose config.yaml provides the env (default: an exported Senior of the 36-bus graph comparison;
#                 all its representations share env settings: rho_threshold 0.95, line_reco, teacher_n1_k208)
#   OUT_DIR       Directory of the episode tables (default results/senior/do_nothing_IEEE36/rollout)
#   N_TASKS       Array tasks (default 32)
#   SBATCH_TIME   Walltime per task (default 01:00:00)
#   DRY_RUN=1     Print the sbatch script instead of submitting.

REPO_ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
cd "$REPO_ROOT"
RUN_DIR="${RUN_DIR:-results/senior/2026_11_11_IEEE36_graph_comparison_senior_v2/complete/eval/senior_s0}"
OUT_DIR="${OUT_DIR:-results/senior/do_nothing_IEEE36/rollout}"

if [[ ! -f "${RUN_DIR}/config.yaml" ]]; then
    echo "No config.yaml in ${RUN_DIR}" >&2
    exit 1
fi
if compgen -G "${OUT_DIR}/episodes_trainenv_*.csv" > /dev/null; then
    echo "${OUT_DIR} already holds episodes_trainenv_*.csv — remove them or set OUT_DIR." >&2
    exit 1
fi

N_TASKS="${N_TASKS:-32}" SBATCH_TIME="${SBATCH_TIME:-01:00:00}" LOG_DIR="$(dirname "${OUT_DIR}")/logs" \
    slurm/unicluster/imitation_rollout_array.sh "${RUN_DIR}" train do_nothing \
    --split-name all --do-nothing --out-dir "${OUT_DIR}"
