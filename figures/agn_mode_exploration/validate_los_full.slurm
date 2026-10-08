#!/bin/bash
#SBATCH --job-name=los-validate
#SBATCH --partition=sched_mit_mvogelsb
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --constraint=rocky8
#SBATCH --array=0-255%12
#SBATCH --output=figures/agn_mode_exploration/data/los_validation_20260922/logs/%A_%a.log

set -euo pipefail
cd /orcd/home/002/yuanbian/project/LyC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
snap=116
if (( SLURM_ARRAY_TASK_ID >= 128 )); then
    snap=121
fi
part=$((SLURM_ARRAY_TASK_ID % 128))
/home/yuanbian/.conda/envs/astro/bin/python figures/agn_mode_exploration/validate_los_full.py run --snap "$snap" --part "$part" --parts 128 --processes "$SLURM_CPUS_PER_TASK"
