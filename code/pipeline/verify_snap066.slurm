#!/bin/bash
#SBATCH --job-name=verify066
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/verify066_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/verify066_%A_%a.out
#SBATCH --array=0-1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --partition=sched_mit_mvogelsb

# snap066 came out of a fresh merge, and the merge is exactly the step that
# scrambled stars/ on seven other snapshots. It gets the same two checks they
# did before anything reads it: the structural contract, then the decisive
# per-star test against the snapshot's own FoF membership.
set -u
VARS=(dtm dustfree)
VAR=${VARS[$SLURM_ARRAY_TASK_ID]}
cd /home/yuanbian/project/LyC/code/pipeline
echo "host=$(hostname) snap=66 variant=$VAR start=$(date -Is)"
~/.conda/envs/astro/bin/python check_stars_integrity.py --snap 66 --variant "$VAR" --physical
~/.conda/envs/astro/bin/python verify_stars_exhaustive.py --snap 66 --variant "$VAR"
rc=$?
echo "end $(date -Is) rc=$rc"
exit $rc
