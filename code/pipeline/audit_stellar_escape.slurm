#!/bin/bash
#SBATCH --job-name=star_units
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-29%2
#SBATCH --output=/orcd/home/002/yuanbian/project/LyC/figures/stellar_escape_normalization_audit/job_%A_%a.out
#SBATCH --error=/orcd/home/002/yuanbian/project/LyC/figures/stellar_escape_normalization_audit/job_%A_%a.err

set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /orcd/home/002/yuanbian/project/LyC
python -u code/analysis/audit_stellar_escape_normalization.py --task "$SLURM_ARRAY_TASK_ID"
