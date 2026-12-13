#!/bin/bash

# Latent-graph analysis of "RAPPO on 36 Final" (Obsidian note) — BWUniCluster. Run after
# `slurm/unicluster/rappo_36bus.sh senior` has finished.
#
# Job chain:
#   1. analysis  (GPU) experiments/rappo36_analysis.py: fixed Tutor val/test state sets, recordings of every Junior,
#                Senior, untrained network (and the Substation GNN Seniors), integrated gradients, graph ablations
#                -> <experiment>/substation/latent_graphs/
#   2. rollouts  (CPU, after 1) argmax test rollouts of every Senior with its graph replaced by its mean graph, the
#                prior and shuffled latent pairs -> eval/senior_s<seed>/rollout_ablation_<kind>/episodes_testenv_*.csv
# Rerunning resumes: existing analysis files are skipped.
#
# Usage (from the repo root):
#   slurm/unicluster/rappo36_analysis.sh <experiment>
#     e.g. slurm/unicluster/rappo36_analysis.sh 2026_12_20_IEEE36_rappo
#
# Environment:
#   GNN_EXPERIMENT     Graph comparison experiment whose Substation GNN Seniors give the action-agreement context
#                      (default 2026_11_11_IEEE36_graph_comparison_senior_v2; empty = none)
#   N_STATES           States per split (default 3000)
#   ROLLOUT_PROCS      Rollout processes (default 16)
#   SBATCH_TIME        Walltime of the analysis job (default 12:00:00)
#   SBATCH_TIME_ROLLOUT  Walltime of the rollout job (default 12:00:00)
#   G2OP_ENV           Grid2Op env (default l2rpn_wcci_2020)
#   SEEDS              Senior seeds of the ablation rollouts (default "0 1 2 3 4")
#   AFTER_JOBS         Job ids (space- or comma-separated) that must finish successfully first, e.g. the running
#                      Seniors: the analysis then waits for them (afterok). Default: start now.
#   DRY_RUN=1          Print the sbatch scripts instead of submitting

set -euo pipefail
USAGE="Usage: rappo36_analysis.sh <experiment>"
EXPERIMENT="${1:?$USAGE}"
REPO_ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
cd "$REPO_ROOT"

EXP_DIR="results/senior/${EXPERIMENT}/substation"
GNN_EXPERIMENT="${GNN_EXPERIMENT-2026_11_11_IEEE36_graph_comparison_senior_v2}"
GNN_DIR="${GNN_EXPERIMENT:+results/senior/${GNN_EXPERIMENT}/substation}"
N_STATES="${N_STATES:-3000}"
ROLLOUT_PROCS="${ROLLOUT_PROCS:-16}"
SBATCH_TIME="${SBATCH_TIME:-12:00:00}"
SBATCH_TIME_ROLLOUT="${SBATCH_TIME_ROLLOUT:-12:00:00}"
G2OP_ENV="${G2OP_ENV:-l2rpn_wcci_2020}"
LOG_DIR="${EXP_DIR}/latent_graphs/logs"
ABLATIONS=(mean prior shuffle)

SEEDS=(${SEEDS:-0 1 2 3 4})
AFTER_JOBS="$(echo "${AFTER_JOBS:-}" | tr ', ' '::' | sed 's/::*/:/g; s/^://; s/:$//')"
if [[ -z "${AFTER_JOBS}" && ! -d "${EXP_DIR}/eval" ]]; then
    echo "No exported Seniors in ${EXP_DIR}/eval (or set AFTER_JOBS to wait for them)" >&2
    exit 1
fi
if [[ -n "${GNN_DIR}" && ! -d "${GNN_DIR}/eval" ]]; then
    echo "No GNN Seniors in ${GNN_DIR}/eval (set GNN_EXPERIMENT, or GNN_EXPERIMENT= for none)" >&2
    exit 1
fi
[[ -n "${DRY_RUN:-}" ]] || mkdir -p "${LOG_DIR}"

ENV_SETUP='module load devel/miniforge
eval "$(conda shell.bash hook)"
conda activate L2RPN
export PYTHONPATH="$(pwd)/src"
echo "Node: $(hostname)"'

# copy_chronics <split>... -> job script lines copying these Grid2Op envs to the node-local SSD
copy_chronics() {
    echo "mkdir -p \$TMPDIR/data_grid2op
for split in $*; do cp -r ~/data_grid2op/${G2OP_ENV}_\$split \$TMPDIR/data_grid2op/; done"
}

# submit <job id to wait for (afterok) or ""> <script on stdin> -> prints the job id
submit() {
    local dependency="$1" script
    script="$(cat)"
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "----- sbatch ${dependency:+--dependency=afterok:${dependency}}" >&2
        echo "${script}" >&2
        echo "DRY_RUN"
        return
    fi
    sbatch --parsable ${dependency:+--dependency=afterok:${dependency}} <<< "${script}"
}

ANALYSIS_JOB=$(submit "${AFTER_JOBS}" <<EOF
#!/bin/bash -l
#SBATCH --export=NIL
#SBATCH --job-name=rappo36_analysis
#SBATCH --output=${LOG_DIR}/analysis.%j.log
#SBATCH --error=${LOG_DIR}/analysis.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=${SBATCH_TIME}
#SBATCH --partition=gpu_h100,gpu_h100_il,gpu_a100_il,gpu_h100_vip1
${ENV_SETUP}
set -e
$(copy_chronics train)
python experiments/rappo36_analysis.py --experiment-dir ${EXP_DIR} ${GNN_DIR:+--gnn-dir ${GNN_DIR}} \
    --n-states ${N_STATES} --device cuda --chronics-dir \$TMPDIR/data_grid2op
EOF
)
echo "Analysis: ${ANALYSIS_JOB}"

ROLLOUT_LINES=""
for seed in "${SEEDS[@]}"; do
    name="senior_s${seed}"
    senior="${EXP_DIR}/eval/${name}"
    for kind in "${ABLATIONS[@]}"; do
        ROLLOUT_LINES+="ROLLOUT_ARGS=\"--graph-ablation ${kind} --mean-graph ${EXP_DIR}/latent_graphs/mean_graphs/${name}.npy\" \\
    LOG_DIR=${LOG_DIR}/rollouts N_PROCS=${ROLLOUT_PROCS} CHRONICS_DIR=\$TMPDIR/data_grid2op \\
    slurm/unicluster/parallel_rollouts.sh ${senior} ${name}_ablation_${kind} test || failed=1
"
    done
done

ROLLOUT_JOB=$(submit "${ANALYSIS_JOB}" <<EOF
#!/bin/bash -l
#SBATCH --export=NIL
#SBATCH --job-name=rappo36_ablation_rollouts
#SBATCH --output=${LOG_DIR}/rollouts.%j.log
#SBATCH --error=${LOG_DIR}/rollouts.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${ROLLOUT_PROCS}
#SBATCH --mem=$((ROLLOUT_PROCS * 3))G
#SBATCH --time=${SBATCH_TIME_ROLLOUT}
#SBATCH --partition=cpu_il,cpu
${ENV_SETUP}
$(copy_chronics test)
failed=0
${ROLLOUT_LINES}
exit \${failed}
EOF
)
echo "Ablation rollouts: ${ROLLOUT_JOB}"
echo "Outputs: ${EXP_DIR}/latent_graphs/ and ${EXP_DIR}/eval/senior_s<seed>/rollout_ablation_<kind>/"
