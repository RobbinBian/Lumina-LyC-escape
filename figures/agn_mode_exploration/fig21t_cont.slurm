#!/bin/bash
#SBATCH --job-name=fig21t
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig21t_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig21t_%j.err
#SBATCH --partition=sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=48
#SBATCH --constraint=rocky8
#SBATCH --mem=150G
#SBATCH --time=20:00:00
set -euo pipefail
cd "$HOME/project/LyC/figures/agn_mode_exploration"
"$HOME/.conda/envs/astro/bin/python3" -u los_response_continuous.py
