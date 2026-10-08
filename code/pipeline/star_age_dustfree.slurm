#!/bin/bash
#SBATCH --job-name=stage_df
#SBATCH --output=/home/yuanbian/project/LyC/logs/star_age_df_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/star_age_df_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
# Build the dust-free star-age photon-rate cache (f_esc(t_star) figures).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC"
echo "[star-age-df] start $(date) on $(hostname)"
"$PY" code/analysis/build_star_age_cache_dustfree.py
echo "[star-age-df] done $(date)"
