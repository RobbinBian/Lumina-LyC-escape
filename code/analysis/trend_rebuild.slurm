#!/bin/bash
#SBATCH --job-name=trendcache
#SBATCH --output=/home/yuanbian/project/LyC/logs/trendcache_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/trendcache_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" -c "
from plot_fesc_mass_driver_diagnostics import load_trend_stats, plot_fesc_estimator_residuals
load_trend_stats(force=True)
plot_fesc_estimator_residuals()
"
