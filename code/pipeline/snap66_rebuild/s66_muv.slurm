#!/bin/bash
#SBATCH --job-name=s66_muv
#SBATCH --output=/home/yuanbian/project/LyC/logs/s66_muv_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/s66_muv_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=120G
#SBATCH --time=8:00:00
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
cd "$HOME/project/LyC/code/analysis"
echo "=== muv snap066 start $(date +%H:%M:%S) ==="
"$HOME/.conda/envs/astro/bin/python" compute_group_uv_luminosity.py --snap 66
echo "=== muv snap066 rc=$? $(date +%H:%M:%S) ==="
