#!/bin/bash
#SBATCH --job-name=fonts
#SBATCH --output=/home/yuanbian/project/LyC/logs/fonts_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fonts_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
set -euo pipefail
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python"
# same four rows as the paper, collision fixed, at the current size and smaller
$PY -u plot_showcase_slab_multiz.py --font-scale 1.0 --out-stem fig00_fonttest_s100
$PY -u plot_showcase_slab_multiz.py --font-scale 0.80 --out-stem fig00_fonttest_s080
$PY -u plot_showcase_slab_multiz.py --font-scale 0.65 --out-stem fig00_fonttest_s065
