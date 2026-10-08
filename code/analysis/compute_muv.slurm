#!/bin/bash
#SBATCH --job-name=muv
#SBATCH --output=/home/yuanbian/project/LyC/logs/muv_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/muv_%A_%a.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-5

set -euo pipefail

SNAPS=(36 57 74 80 92 121)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
PYTHON=${PYTHON:-$HOME/.conda/envs/astro/bin/python}

${PYTHON} -u /home/yuanbian/project/LyC/code/analysis/compute_group_uv_luminosity.py --snap ${SNAP}
