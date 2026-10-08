#!/bin/bash
#SBATCH --job-name=merge066
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/merge066_%j.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/merge066_%j.out
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=10:00:00
#SBATCH --partition=sched_mit_mvogelsb

# snap066 merge. Both the runlist and the partials live on the newgc side, so
# the dirs are passed explicitly -- merge.slurm's defaults point elsewhere.
# Written as a script, not sbatch --wrap, because --wrap has silently dropped
# arguments here before.
set -euo pipefail
echo "[merge066] start $(date -Is) on $(hostname)"
cd /home/yuanbian/project/LyC
~/.conda/envs/astro/bin/python code/pipeline/pipeline_halo.py \
    --snap 66 --merge --dtm both \
    --tables-dir /home/yuanbian/project/LyC/tables_newgc \
    --catalogs-dir /home/yuanbian/orcd/pool/LyC/catalogs_newgc
echo "[merge066] done $(date -Is)"
