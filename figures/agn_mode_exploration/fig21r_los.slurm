#!/bin/bash
#SBATCH --job-name=fig21r_los
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig21r_los_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig21r_los_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
set -euo pipefail
cd "$HOME/project/LyC/figures/agn_mode_exploration"
"$HOME/.conda/envs/astro/bin/python3" -u los_column_vs_lambda.py
