#!/bin/bash
#SBATCH --job-name=fig09c
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig09c_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig09c_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=64G
#SBATCH --time=6:00:00
# Rebuild fig09c's f_esc-distribution cache with 111/116 added and the stale
# pre-backfill 126/136 dropped (cache filename bumped to _v2 so the 07-18 npz
# cannot be silently reused).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[fig09c] start $(date) on $(hostname)"
"$PY" plot_fig09c_fesc_distribution.py
cp -v "$HOME/project/LyC/figures/modern_astrophysics_series/fig09c_fesc_distribution.pdf" \
      "$HOME/project/LyC/text/fig/"
echo "[fig09c] done $(date)"
