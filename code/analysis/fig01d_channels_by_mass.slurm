#!/bin/bash
#SBATCH --job-name=fig01d
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig01d_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig01d_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -euo pipefail

PYTHON=${PYTHON:-$HOME/.conda/envs/astro/bin/python}
SCRIPT_DIR=/home/yuanbian/project/LyC/code/analysis

${PYTHON} -u ${SCRIPT_DIR}/plot_absorption_channels_by_mass.py "$@"
