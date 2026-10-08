#!/bin/bash
#SBATCH --job-name=muv121
#SBATCH --output=/home/yuanbian/project/LyC/logs/muv121_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/muv121_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
# Add snap 121 (z=4.753) to the muv_xiion dust-free cache and re-render the
# two figures that consume it. 121 was excluded 2026-08-14 while its ion
# catalog was still being merged; _diag_muv_ion_join.py cleared it 2026-08-19.
set -uo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[muv121] start $(date) on $(hostname)"

"$PY" _extend_muv_cache_snap.py 121 || { echo "[muv121] cache extend FAILED"; exit 1; }
echo "=== cache extended $(date) ==="

"$PY" plot_muv_xiion_observational_axis.py; echo "[muv_xiion] rc=$?"
"$PY" plot_muv_budget_truncation.py;        echo "[fig20] rc=$?"

echo "[muv121] done $(date)"
