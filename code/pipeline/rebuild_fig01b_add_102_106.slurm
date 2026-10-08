#!/bin/bash
#SBATCH --job-name=fig01b7
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig01b7_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig01b7_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=180G
#SBATCH --time=12:00:00
# 2026-08-10: EXCLUDED_SNAPS in plot_global_emissivity_overview.py dropped
# 102/106 (pat campaign landed 2026-08-09; the undersized-merge reason for
# excluding them no longer applies). Cache bumped v6 -> v7 to keep the old
# figure reproducible. Rebuild the v7 cache, the canonical "columns" figure
# (matches dustfree_rebuild_A.slurm's batch A), and the --halo-only variant
# that text/fig/fig01b_global_emissivity_overview_haloonly.pdf is copied
# from, then rerun reionization consistency against the new cache.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[fig01b7] start $(date) on $(hostname)"
"$PY" plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins
"$PY" plot_global_emissivity_overview.py --smooth --overlay-thesan --thesan-mass-bins --halo-only
echo "[fig01b7] rerunning reionization consistency on the v7 emissivity cache"
"$PY" plot_reionization_consistency.py
echo "[fig01b7] done $(date)"
