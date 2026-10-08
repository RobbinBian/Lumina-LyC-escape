#!/bin/bash
#SBATCH --job-name=fig9df
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig9df_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig9df_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" plot_fig5_fig6_catalog_style.py
