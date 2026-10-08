#!/bin/bash
#SBATCH --job-name=slopegraph
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/slopegraph_%j.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/slopegraph_%j.out
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G
#SBATCH --partition=sched_mit_mvogelsb

# The leaker slopegraph is the one main-text figure whose conclusions can
# actually move: every quantity it plots is per-star, and on snap116/121 all
# but ~0.1% of the stars/gid labels were wrong before the repair.
#
# It pulls from three caches. morphology_lines and escape_source_geometry are
# already rebuilt; massive_leaker_source_age_snap{080,092,097} were still the
# 08-20 pre-repair build, so they are removed here to force a rebuild. Copies
# of the old ones are kept under _pre_stars_repair_bak for the comparison.
set -u
C=/home/yuanbian/project/LyC/figures/_intermediate_cache/modern_astrophysics_series
echo "[slopegraph] start $(date -Is) on $(hostname)"
for f in "$C"/massive_leaker_source_age_snap*_v1.npz; do
    [ -f "$f" ] && rm -v "$f"
done
cd /home/yuanbian/project/LyC/code/analysis
~/.conda/envs/astro/bin/python plot_leaker_mechanism_slopegraph.py
rc=$?
echo "[slopegraph] end $(date -Is) rc=$rc"
exit $rc
