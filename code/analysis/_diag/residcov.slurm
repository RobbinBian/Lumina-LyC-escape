#!/bin/bash
#SBATCH --job-name=residcov
#SBATCH --output=/home/yuanbian/project/LyC/logs/residcov_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/residcov_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python" -u _diag/_diag_resid_coverage_highz.py \
    --snaps 48 57 74 86 97 121
