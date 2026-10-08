#!/bin/bash
#SBATCH --job-name=fig21s
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig21s_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig21s_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail
cd "$HOME/project/LyC/figures/agn_mode_exploration"
"$HOME/.conda/envs/astro/bin/python3" -u los_natural_experiment.py 
