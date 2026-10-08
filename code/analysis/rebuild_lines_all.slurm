#!/bin/bash
#SBATCH --job-name=lines_all
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/lines_all_%j.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/lines_all_%j.out
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G
#SBATCH --partition=sched_mit_mvogelsb
set -u
cd /home/yuanbian/project/LyC/code/analysis
echo "[lines] start $(date -Is) on $(hostname)"
~/.conda/envs/astro/bin/python -c "import plot_massive_leaker_morphology_lines as m; m.build_cache(force=True)"
echo "[lines] end $(date -Is) rc=$?"
