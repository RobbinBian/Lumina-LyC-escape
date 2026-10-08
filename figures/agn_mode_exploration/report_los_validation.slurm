#!/bin/bash
#SBATCH --job-name=los-validation-report
#SBATCH --partition=sched_mit_mvogelsb
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --constraint=rocky8
#SBATCH --output=figures/agn_mode_exploration/data/los_validation_20260922/logs/report_%j.log

set -euo pipefail
cd /orcd/home/002/yuanbian/project/LyC
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/yuanbian/.conda/envs/astro/bin/python figures/agn_mode_exploration/report_los_validation.py --require-complete
