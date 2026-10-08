#!/bin/bash
#SBATCH --job-name=gammaHI057
#SBATCH --output=/home/yuanbian/project/LyC/logs/gammaHI_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/gammaHI_%A_%a.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00

set -euo pipefail

SNAP=${SNAP:-57}
NPIX=${NPIX:-1600}
NUM_TASKS=${NUM_TASKS:-256}
CHUNK_SIZE=${CHUNK_SIZE:-2000000}
PYTHON=${PYTHON:-$HOME/.conda/envs/astro/bin/python}
SCRIPT=/home/yuanbian/project/LyC/code/analysis/plot_los_gamma_hi_full.py

${PYTHON} -u ${SCRIPT} \
  --snap ${SNAP} \
  --npix ${NPIX} \
  --chunk-size ${CHUNK_SIZE} \
  --task-id ${SLURM_ARRAY_TASK_ID} \
  --num-tasks ${NUM_TASKS}
