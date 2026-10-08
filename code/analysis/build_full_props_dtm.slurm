#!/bin/bash
#SBATCH --job-name=fullprops_dtm
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/fullprops_dtm_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/fullprops_dtm_%A_%a.out
#SBATCH --array=0-14
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=200G
#SBATCH --partition=sched_mit_mvogelsb
set -u
SNAPS=(24 36 48 57 66 74 80 86 92 97 102 106 111 116 121)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
cd /home/yuanbian/project/LyC/code/analysis
echo "host=$(hostname) snap=$SNAP start=$(date -Is)"
~/.conda/envs/astro/bin/python build_full_source_property_cache.py --snap "$SNAP" --variant dtm
echo "end $(date -Is) rc=$?"
