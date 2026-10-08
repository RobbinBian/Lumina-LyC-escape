#!/bin/bash
#SBATCH --job-name=k10
#SBATCH --output=/home/yuanbian/project/LyC/logs/k10_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/k10_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python"
$PY -u plot_showcase_slab_multiz.py --fesc-smooth-cmpc 10 \
    --out-stem fig00_showcase_slab_multiz_k10
$PY -u _diag/plot_shuffle_compare.py --kernel-cmpc 10
