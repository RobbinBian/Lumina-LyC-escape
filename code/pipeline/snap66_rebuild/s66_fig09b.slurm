#!/bin/bash
#SBATCH --job-name=s66_fig09b
#SBATCH --output=/home/yuanbian/project/LyC/logs/s66_fig09b_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/s66_fig09b_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
$HOME/.conda/envs/astro/bin/python3 plot_fesc_mass_driver_diagnostics.py
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig09b_fesc_estimator_residuals.pdf /home/yuanbian/project/LyC/text/fig/
cp -v /home/yuanbian/project/LyC/figures/modern_astrophysics_series/fig09b_fesc_estimator_residuals.png /home/yuanbian/project/LyC/text/fig/
