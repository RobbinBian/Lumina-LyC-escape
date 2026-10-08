#!/bin/bash
#SBATCH --job-name=repair_pid
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/repair_pid_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/repair_pid_%A_%a.out
#SBATCH --array=3-13
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --partition=sched_mit_mvogelsb

# Exact particle-ID relabelling of the scrambled stars/ groups.
# One array task per (snapshot, variant) file so a failure isolates to one
# file; every task re-derives its answer from the snapshot, never from the
# catalog's current labels, so tasks are independent and re-runnable.

set -u
SNAPS=(80 80 86 86 97 97 102 102 106 106 116 116 121 121)
VARS=(dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree dtm dustfree)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
VAR=${VARS[$SLURM_ARRAY_TASK_ID]}

echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID snap=$SNAP variant=$VAR"
echo "start $(date -Is)"

cd /home/yuanbian/project/LyC/code/pipeline
~/.conda/envs/astro/bin/python repair_stars_gid_by_pid.py \
    --snap "$SNAP" --variant "$VAR" --apply
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
