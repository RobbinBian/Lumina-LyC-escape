#!/bin/bash
#SBATCH --job-name=rt_prepare
#SBATCH --partition=mit_normal
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
ROOT=/orcd/home/002/yuanbian/project/LyC
CAMPAIGN="$ROOT/figures/rt_recovery_20260918_merge"
STORAGE=/orcd/pool/008/yuanbian/LyC/rt_recovery_20260918_merge
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
cd "$ROOT"
exec "$HOME/.conda/envs/astro/bin/python" -u code/pipeline/prepare_recovered_catalog.py \
    --completion figures/rt_recovery_20260918_retry/rt_completion.json \
    --parent figures/rt_recovery_20260917/manifest.json \
    --output-dir "$STORAGE/corrected" --report-dir "$CAMPAIGN/preparation" \
    --snap "${1:-${SLURM_ARRAY_TASK_ID:?Snapshot required}}"
