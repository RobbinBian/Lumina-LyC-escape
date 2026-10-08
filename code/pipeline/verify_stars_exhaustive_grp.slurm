#!/bin/bash
#SBATCH --job-name=verify_stars
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/verify_stars_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/verify_stars_%A_%a.out
#SBATCH --array=0-13
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --partition=sched_mit_mvogelsb

# Per-star verification of every repaired file. Runs only after the repair
# array succeeds, and re-derives the answer from the snapshot, so it shares
# no code path with the repair's own probe-based decision.

set -u
SNAPS=(80 80 86 86 97 97 102 102 106 106 116 116 121 121)
VARS=(dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
VAR=${VARS[$SLURM_ARRAY_TASK_ID]}

echo "host=$(hostname) snap=$SNAP variant=$VAR start=$(date -Is)"
cd /home/yuanbian/project/LyC/code/pipeline
~/.conda/envs/astro/bin/python verify_stars_exhaustive.py --snap "$SNAP" --variant "$VAR"
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
