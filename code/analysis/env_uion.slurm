#!/bin/bash
#SBATCH --job-name=envuion
#SBATCH --output=/home/yuanbian/project/LyC/logs/envuion_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envuion_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" _env_uion.py
