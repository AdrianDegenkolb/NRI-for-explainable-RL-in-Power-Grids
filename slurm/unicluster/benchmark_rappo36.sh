#!/bin/bash

# Phase 0 of "RAPPO on 36 Final": compute cost of RAPPO vs the Substation GCN (experiments/benchmark_rappo36.py)
# on one GPU node — BWUniCluster. Times training steps on GPU and CPU and single-observation inference on CPU.
#
# Usage (from the repo root):
#   slurm/unicluster/benchmark_rappo36.sh [extra benchmark_rappo36.py arguments...]
#
# Output: results/benchmark/rappo36_<job id>.json and the printed tables in results/benchmark/job.<job id>.log
#
# Environment:
#   SBATCH_TIME   Walltime (default 02:00:00; converting 4096 states takes a few minutes)
#   G2OP_ENV      Grid2Op env copied to $TMPDIR (default l2rpn_wcci_2020)

REPO_ROOT="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")"
cd "$REPO_ROOT"
OUT_DIR="results/benchmark"
mkdir -p "$OUT_DIR"
SBATCH_TIME="${SBATCH_TIME:-02:00:00}"
G2OP_ENV="${G2OP_ENV:-l2rpn_wcci_2020}"

sbatch <<EOF
#!/bin/bash -l
#SBATCH --export=NONE
#SBATCH --job-name=benchmark_rappo36
#SBATCH --output=${OUT_DIR}/job.%j.log
#SBATCH --error=${OUT_DIR}/job.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=${SBATCH_TIME}
#SBATCH --partition=gpu_h100,gpu_a100_il,gpu_h100_il,gpu_h100_vip1

module load devel/miniforge
eval "\$(conda shell.bash hook)"
conda activate L2RPN
echo "Node: \$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p \$TMPDIR/data_grid2op
cp -r ~/data_grid2op/${G2OP_ENV}_train \$TMPDIR/data_grid2op/

PYTHONPATH="\$(pwd)/src" python experiments/benchmark_rappo36.py \
    --chronics-dir \$TMPDIR/data_grid2op --devices cuda cpu --cpu-threads 8 \
    --out ${OUT_DIR}/rappo36_\${SLURM_JOB_ID}.json $*
EOF
