#!/bin/bash
#SBATCH --job-name=rsrcmech
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/rsrcmech_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/rsrcmech_%A_%a.out
#SBATCH --array=0-1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --partition=sched_mit_mvogelsb

# Gas-side test of the r_src sign reversal: snap121 carries the effect,
# snap057 is the null-effect control.
set -u
SNAPS=(121 57)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
cd /home/yuanbian/project/LyC/code/analysis
echo "host=$(hostname) snap=$SNAP start=$(date -Is)"
~/.conda/envs/astro/bin/python test_rsrc_gas_mechanism.py --snap "$SNAP"
echo "end $(date -Is) rc=$?"
