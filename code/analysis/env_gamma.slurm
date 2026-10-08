#!/bin/bash
#SBATCH --job-name=envgam
#SBATCH --output=/home/yuanbian/project/LyC/logs/envgam_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envgam_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python3" _env_gamma_local_test.py
