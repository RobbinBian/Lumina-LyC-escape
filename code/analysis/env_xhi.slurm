#!/bin/bash
#SBATCH --job-name=envxhi
#SBATCH --output=/home/yuanbian/project/LyC/logs/envxhi_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envxhi_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
set -euo pipefail
cd "$HOME/project/LyC"
"$HOME/.conda/envs/astro/bin/python3" code/analysis/check_env_xhi.py
