#!/bin/bash
#SBATCH --job-name=mhalobud
#SBATCH --output=/home/yuanbian/project/LyC/logs/mhalobud_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/mhalobud_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
# Resumable: snapshots already in the cache are skipped, so a requeue after a
# timeout picks up where it stopped. snap024 is done already.
"$HOME/.conda/envs/astro/bin/python3" build_mhalo_budget_cache.py
