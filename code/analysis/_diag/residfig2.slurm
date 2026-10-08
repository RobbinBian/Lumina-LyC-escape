#!/bin/bash
#SBATCH --job-name=residfig2
#SBATCH --output=/home/yuanbian/project/LyC/logs/residfig2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/residfig2_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
set -euo pipefail
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python"
$PY -u _diag/_diag_resid_vs_xhi.py
$PY -u plot_showcase_slab_multiz.py --fesc-row-source resid --fesc-smooth-cmpc 5 \
    --out-stem fig00_showcase_slab_multiz_resid
