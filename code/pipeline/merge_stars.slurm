#!/bin/bash
#SBATCH --job-name=merge_stars
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/merge_stars_%A.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/merge_stars_%A.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --export=ALL

# Usage:
#   sbatch --export=ALL,CATALOG=/path/to/ion_121_dtm.hdf5,PARTIAL_DIR=/path/to/partial_snap121_dtm merge_stars.slurm

CATALOG=${CATALOG:?"Error: CATALOG not set"}
PARTIAL_DIR=${PARTIAL_DIR:?"Error: PARTIAL_DIR not set"}
WORKERS=${WORKERS:-8}

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

. /etc/profile.d/modules.sh
export HDF5_USE_FILE_LOCKING=FALSE

PYTHON="$HOME/.conda/envs/astro/bin/python3"

echo "[INFO] Stars merge: catalog=${CATALOG}"
echo "[INFO] partial_dir=${PARTIAL_DIR}"
echo "[INFO] workers=${WORKERS}"
echo "[INFO] Hostname: $(hostname)"
date

PYTHONUNBUFFERED=1 "${PYTHON}" "${PIPELINE_DIR}/merge_stars.py" \
    --catalog "${CATALOG}" \
    --partial-dir "${PARTIAL_DIR}" \
    --workers "${WORKERS}" \
    --verbose

echo "[INFO] Stars merge finished"
date
