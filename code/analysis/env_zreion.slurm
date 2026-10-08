#!/bin/bash
#SBATCH --job-name=envzr
#SBATCH --output=/home/yuanbian/project/LyC/logs/envzr_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envzr_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" _env_zreion.py
