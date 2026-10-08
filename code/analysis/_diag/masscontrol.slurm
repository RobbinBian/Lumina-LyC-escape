#!/bin/bash
#SBATCH --job-name=mctrl
#SBATCH --output=/home/yuanbian/project/LyC/logs/mctrl_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/mctrl_%A_%a.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0
set -euo pipefail
SNAPS=(111 74 92 121)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python" -u _diag/_diag_mass_controlled_field.py --snap ${SNAP}
