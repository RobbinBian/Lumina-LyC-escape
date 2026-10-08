#!/bin/bash
#SBATCH --job-name=gammaHImerge
#SBATCH --output=/home/yuanbian/project/LyC/logs/gammaHI_merge_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/gammaHI_merge_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail

SNAP=${SNAP:-57}
NPIX=${NPIX:-1600}
NUM_TASKS=${NUM_TASKS:-256}
PYTHON=${PYTHON:-$HOME/.conda/envs/astro/bin/python}
SCRIPT=/home/yuanbian/project/LyC/code/analysis/plot_los_gamma_hi_full.py

${PYTHON} -u ${SCRIPT} \
  --snap ${SNAP} \
  --npix ${NPIX} \
  --num-tasks ${NUM_TASKS} \
  --merge
