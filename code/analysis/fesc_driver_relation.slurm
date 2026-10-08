#!/bin/bash
#SBATCH --job-name=fescdrv
#SBATCH --output=/home/yuanbian/project/LyC/logs/fescdrv_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fescdrv_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC"
echo "[fescdrv] start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/analysis/build_fesc_driver_relation_cache.py
echo "[fescdrv] done $(date)"
