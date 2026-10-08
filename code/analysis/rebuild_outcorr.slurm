#!/bin/bash
#SBATCH --job-name=outcorr
#SBATCH --output=/home/yuanbian/project/LyC/logs/outcorr_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/outcorr_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python3"
echo "=== Fig 7 (property escape sweep grid), v4 with outside-star correction"
"$PY" plot_property_escape_sweep_grid.py --only mhalo --force
echo "=== Fig 9 + Fig 10 (fig5/fig6 catalog style), v7 with outside_only"
"$PY" plot_fig5_fig6_catalog_style.py
echo "=== done"
