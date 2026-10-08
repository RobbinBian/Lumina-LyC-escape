#!/bin/bash
#SBATCH --job-name=pcdiag
#SBATCH --output=/home/yuanbian/project/LyC/logs/pcdiag_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pcdiag_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=120G
#SBATCH --time=8:00:00
# The numbers in main.tex that no figure rebuild refreshes. correct_outside_stars
# ran across all 14 snapshots, so these have to be re-measured too.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$1] start $(date +%H:%M:%S) ==="; if $PY "$@"; then echo "=== [$1] OK ==="; else echo "=== [$1] FAILED ==="; fi; }
run _diag_fbar_from_catalog.py       # line 206 baryon fraction
run _diag_gid_gaps.py                # completeness / gid gaps
run _diag_vintage_crossing.py        # gid join still clean after corrfix
echo "=== diag done $(date) ==="
