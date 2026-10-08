#!/bin/bash
#SBATCH --job-name=envxhipl
#SBATCH --output=/home/yuanbian/project/LyC/logs/envxhipl_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envxhipl_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" _env_xhi_plane.py
