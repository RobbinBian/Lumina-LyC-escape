#!/bin/bash
#SBATCH --job-name=rebuild_star
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/rebuild_star_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/rebuild_star_%A_%a.out
#SBATCH --array=0-3
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --partition=sched_mit_mvogelsb

# Rebuild every cache that reads the catalogs' per-halo stars/ group, now
# that the scrambled gid labels are repaired (jobs 21129487 / 21141378) and
# verified star by star (21141382 / 21145984). Split one job per builder so a
# slow one does not hold up the rest.

set -u
cd /home/yuanbian/project/LyC/code/analysis
PY=~/.conda/envs/astro/bin/python
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID start=$(date -Is)"

case $SLURM_ARRAY_TASK_ID in
  0) $PY build_escape_geometry_mechanism_cache.py --mode escape-source --snaps all --force ;;
  1) $PY plot_source_age_ndot_relation.py --force ;;
  2) $PY build_star_age_cache_dustfree.py ;;
  3) $PY plot_source_term_concentration.py ;;
esac
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
