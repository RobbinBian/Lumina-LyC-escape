#!/bin/bash
#SBATCH --job-name=sweepgrid
#SBATCH --output=/home/yuanbian/project/LyC/logs/sweepgrid_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/sweepgrid_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" -c "
from plot_property_escape_sweep_grid import plot
plot(force=True)
"
