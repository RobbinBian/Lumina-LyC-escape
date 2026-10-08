#!/bin/bash
#SBATCH --job-name=stage_fix
#SBATCH --output=/home/yuanbian/project/LyC/logs/star_age_fixed_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/star_age_fixed_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
set -euo pipefail
cd "$HOME/project/LyC"
echo "[stage_fix] start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/analysis/build_star_age_cache_fixed.py
echo "[stage_fix] done $(date)"
