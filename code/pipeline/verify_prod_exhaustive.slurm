#!/bin/bash
#SBATCH --job-name=verify_prod
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/verify_prod_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/verify_prod_%A_%a.out
#SBATCH --array=0-15
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --partition=sched_mit_mvogelsb

# Per-star verification of the production catalogs that the repair did NOT
# touch. The r(logM*,log n*) screen rises monotonically with snapshot number
# (0.716 at snap024 up to 0.963 at snap121), so a single threshold cannot
# judge the high-redshift end -- only the exhaustive per-star test can.
# 080/086/097/102/116/121 are hardlinks to the repaired files and are skipped.

set -u
SNAPS=(24 24 36 36 48 48 57 57 74 74 92 92 111 111 126 136)
VARS=(dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dustfree dustfree)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
VAR=${VARS[$SLURM_ARRAY_TASK_ID]}

export LYC_CATALOG_DIR=/home/yuanbian/orcd/pool/LyC/catalogs
echo "host=$(hostname) snap=$SNAP variant=$VAR start=$(date -Is)"
cd /home/yuanbian/project/LyC/code/pipeline
~/.conda/envs/astro/bin/python verify_stars_exhaustive.py --snap "$SNAP" --variant "$VAR"
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
