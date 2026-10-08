#!/bin/bash
#SBATCH --job-name=gasverify
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/gasverify_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/gasverify_%A_%a.out
#SBATCH --array=0-3
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --partition=sched_mit_mvogelsb

# Direct check of the simulation gas behind the snap097 f_HI dip: mass-weighted
# neutral fraction per halo from PartType0/HII_Fraction, no radiative transfer
# in the loop. One snapshot per task so the four run side by side.
set -u
SNAPS=(86 92 97 102)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
cd /home/yuanbian/project/LyC/code/analysis
echo "host=$(hostname) snap=$SNAP start=$(date -Is)"
~/.conda/envs/astro/bin/python verify_gas_neutral_fraction.py --snaps "$SNAP" --n-halo 300
echo "end $(date -Is) rc=$?"
