#!/bin/bash
#SBATCH --job-name=merge_catalog
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/merge_%A.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/merge_%A.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --export=ALL

# Usage: sbatch --export=ALL,SNAP=121,DTM=both merge_catalog.slurm

SNAP=${SNAP:?"Error: SNAP not set"}
DTM=${DTM:-both}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

. /etc/profile.d/modules.sh
export HDF5_USE_FILE_LOCKING=FALSE

PYTHON="$HOME/.conda/envs/astro/bin/python3"
cd "${PIPELINE_DIR}"

echo "[INFO] Starting merge: snap=${SNAP} dtm=${DTM}"
echo "[INFO] Hostname: $(hostname)"
date

PYTHONUNBUFFERED=1 "${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --merge \
    --dtm "${DTM}" \
    --no-stars \
    --verbose

echo "[INFO] Merge finished"
date
