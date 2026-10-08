#!/bin/bash
#SBATCH --job-name=mstar200
#SBATCH --output=/home/yuanbian/project/LyC/logs/mstar200_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/mstar200_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" plot_mstar_mhalo_relation.py
