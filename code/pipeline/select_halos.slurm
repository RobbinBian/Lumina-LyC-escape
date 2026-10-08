#!/bin/bash
#SBATCH --job-name=select_halos
#SBATCH --output=/home/yuanbian/project/LyC/logs/select_halos_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/select_halos_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

# =============================================================================
# SLURM Job for Step1: Select Halos
#
# This job runs select_halos.py to generate runlists for all snapshots.
# Usage:
#   sbatch select_halos.slurm                    # all snapshots
#   sbatch --export=ALL,SNAP=100 select_halos.slurm  # single snapshot
# =============================================================================

set -euo pipefail

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
module purge
module load gcc/11.2.0 hdf5/1.10.5-cxx

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

echo "[INFO] Host: $(hostname)"
echo "[INFO] Pipeline dir: ${PIPELINE_DIR}"

cd "${PIPELINE_DIR}"

if [[ -n "${SNAP:-}" ]]; then
    echo "[INFO] Processing single snapshot: ${SNAP}"
    python select_halos.py --snap "${SNAP}"
else
    echo "[INFO] Processing all snapshots"
    python select_halos.py
fi

echo "[DONE] Step1 completed"