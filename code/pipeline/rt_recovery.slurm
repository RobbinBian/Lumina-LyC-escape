#!/bin/bash
#SBATCH --job-name=rt_recovery
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1460]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00

set -euo pipefail
MANIFEST=${1:?Usage: rt_recovery.slurm MANIFEST}
ROOT=/orcd/home/002/yuanbian/project/LyC
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
cd "$ROOT/code/pipeline"
exec "$HOME/.conda/envs/astro/bin/python" -u run_recovery_campaign_task.py \
    --manifest "$MANIFEST" --task-index "${SLURM_ARRAY_TASK_ID:?Array task required}"
