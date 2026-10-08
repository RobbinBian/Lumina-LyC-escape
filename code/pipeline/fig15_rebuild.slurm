#!/bin/bash
#SBATCH --job-name=fig15
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig15_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig15_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=4:00:00
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
echo "=== fig15 start $(date) ==="
"$PY" plot_reionization_consistency.py; rc=$?
echo "=== fig15 rc=$rc $(date) ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
[ -f "$SRC/fig15_reionization_consistency.pdf" ] && cp -v "$SRC/fig15_reionization_consistency.pdf" "$DST/"
