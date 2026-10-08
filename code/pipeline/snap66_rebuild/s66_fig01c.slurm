#!/bin/bash
#SBATCH --job-name=s66_fig01c
#SBATCH --output=/home/yuanbian/project/LyC/logs/s66_fig01c_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/s66_fig01c_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
$HOME/.conda/envs/astro/bin/python3 plot_global_absorption_channels.py
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig01c_global_absorption_channels_no126_136.pdf /home/yuanbian/project/LyC/text/fig/fig01c_global_absorption_channels.pdf
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig01c_global_absorption_channels_no126_136.png /home/yuanbian/project/LyC/text/fig/fig01c_global_absorption_channels.png
