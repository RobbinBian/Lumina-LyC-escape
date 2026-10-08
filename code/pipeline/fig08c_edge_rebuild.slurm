#!/bin/bash
#SBATCH --job-name=fig08c_reb
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig08c_reb_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig08c_reb_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" plot_property_density_atlas.py
