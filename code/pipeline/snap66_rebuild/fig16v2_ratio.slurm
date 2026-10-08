#!/bin/bash
#SBATCH --job-name=fig16v2r
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig16v2r_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig16v2r_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" -u plot_sightline_bias_v2.py --rebuild
