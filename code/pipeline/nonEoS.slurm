#!/bin/bash
#SBATCH --job-name=nonEoS
#SBATCH --output=/home/yuanbian/project/LyC/logs/nonEoS_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/nonEoS_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=6:00:00
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python" _diag_nonEoS_ism.py
echo "rc=$?"
