#!/bin/bash
#SBATCH --job-name=s66_fig09c
#SBATCH --output=/home/yuanbian/project/LyC/logs/s66_fig09c_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/s66_fig09c_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
$HOME/.conda/envs/astro/bin/python3 plot_fig09c_fesc_distribution.py
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig09c_fesc_distribution.pdf /home/yuanbian/project/LyC/text/fig/
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig09c_fesc_distribution.png /home/yuanbian/project/LyC/text/fig/
