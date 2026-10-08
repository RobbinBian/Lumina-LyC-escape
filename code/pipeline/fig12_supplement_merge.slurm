#!/bin/bash
#SBATCH --job-name=fig12merge
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig12_supplement_merge_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig12_supplement_merge_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --export=ALL

# Merge Fig. 12 supplement partial catalogs into:
# /home/yuanbian/orcd/pool/LyC/catalogs_fig12_supplement/ion_XXX_dtm.hdf5
#
# Example:
#   sbatch --export=ALL,SNAP=036 fig12_supplement_merge.slurm

set -euo pipefail

SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=036"}
DTM=${DTM:-auto}

cd "$HOME/project/LyC/code/pipeline"
PYTHON="$HOME/.conda/envs/astro/bin/python3"

echo "[merge] Fig12 supplement snap=${SNAP} dtm=${DTM} start $(date) on $(hostname)"
"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --merge \
    --dtm "${DTM}" \
    --no-stars \
    --tables-dir /home/yuanbian/orcd/pool/LyC/tables_fig12_supplement \
    --catalogs-dir /home/yuanbian/orcd/pool/LyC/catalogs_fig12_supplement
echo "[merge] done $(date)"
