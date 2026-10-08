#!/bin/bash
#SBATCH --job-name=fig09c14
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig09c14_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig09c14_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail

PYTHON=${PYTHON:-$HOME/.conda/envs/astro/bin/python}
SCRIPT_DIR=/home/yuanbian/project/LyC/code/analysis

${PYTHON} -u ${SCRIPT_DIR}/plot_fig09c_fesc_distribution.py
${PYTHON} -u ${SCRIPT_DIR}/plot_fig14_dust_comparison_summary.py
