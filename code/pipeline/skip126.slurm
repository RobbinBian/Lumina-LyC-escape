#!/bin/bash
#SBATCH --job-name=skip126
#SBATCH --output=/home/yuanbian/project/LyC/logs/skip126_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/skip126_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=3:00:00
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python" _diag_snap126_skips.py
echo "rc=$?"
