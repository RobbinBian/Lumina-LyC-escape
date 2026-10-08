#!/bin/bash
#SBATCH --job-name=rebuild_fig2
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/rebuild_fig2_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/rebuild_fig2_%A_%a.out
#SBATCH --array=0-4
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=220G
#SBATCH --partition=sched_mit_mvogelsb

# Round 2 of the post-repair rebuild:
#   0-2  the three main-text figures that touch stars/ on the M_stars
#        fallback path (fig08, fig06c, fig01b)
#   3    source-term concentration, which round 1 failed on: its
#        DEFAULT_SNAPS lists 126/131 and catalogs_newgc has neither. That is
#        an old config mismatch, not fallout from the repair.
#   4    the massive-leaker line cache the slopegraph reads. Its builder has
#        no CLI and main() hardcodes force=False, so build_cache is called
#        directly to force it.

set -u
cd /home/yuanbian/project/LyC/code/analysis
PY=~/.conda/envs/astro/bin/python
NEWGC_SNAPS="24 36 48 57 74 80 92 97 102 106 111 116 121"
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID start=$(date -Is)"

case $SLURM_ARRAY_TASK_ID in
  0) $PY plot_mstar_halo_number_density.py --force ;;
  1) $PY plot_property_escape_sweep_grid.py --force ;;
  2) $PY plot_global_emissivity_overview.py --force ;;
  3) $PY plot_source_term_concentration.py --snaps $NEWGC_SNAPS --force ;;
  4) $PY -c "import plot_massive_leaker_morphology_lines as m; m.build_cache(force=True); m.main()" ;;
esac
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
