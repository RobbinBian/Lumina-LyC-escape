#!/bin/bash
#SBATCH --job-name=retry_miss
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/retry_missing_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/retry_missing_%A_%a.out
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=8000
#SBATCH --time=2-00:00:00
#SBATCH --export=ALL

# =============================================================================
# Targeted retry for specific missing GIDs.
#
# Usage:
#   # Dustfree missing (15445 halos / 100 tasks ≈ 155 halos/task):
#   sbatch --export=ALL,SNAP=121,DTM=0,GID_FILE=$HOME/project/LyC/tables/missing_gids_dustfree.txt,NUM_TASKS=100 \
#          --array=0-99 retry_missing.slurm
#
#   # DTM missing (7415 halos / 50 tasks ≈ 149 halos/task):
#   sbatch --export=ALL,SNAP=121,DTM=auto,GID_FILE=$HOME/project/LyC/tables/missing_gids_dtm.txt,NUM_TASKS=50 \
#          --array=0-49 retry_missing.slurm
# =============================================================================

set -euo pipefail

SNAP=${SNAP:?"Error: SNAP not set"}
DTM=${DTM:?"Error: DTM not set (0 or auto)"}
GID_FILE=${GID_FILE:?"Error: GID_FILE not set"}
NUM_TASKS=${NUM_TASKS:?"Error: NUM_TASKS not set"}

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MPIRUN="/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/bin/mpirun"

# Explicit COLT_EXE: this script bypasses pipeline_halo.slurm's env-based
# override, so without this it silently falls back to config.py's default.
COLT_EXE=${COLT_EXE:-"$HOME/colt/colt_nompi"}

# IMPORTANT: offset task IDs beyond main pipeline range to avoid overwriting
# partial files (main pipeline uses task IDs 0..NUM_TASKS_TOTAL-1 = 0..4459).
# Retry tasks start at RETRY_OFFSET so partial files don't collide.
RETRY_OFFSET=${RETRY_OFFSET:-5000}
TASK_ID=$(( SLURM_ARRAY_TASK_ID + RETRY_OFFSET ))

echo "[INFO] Retry missing: task ${TASK_ID} (array=${SLURM_ARRAY_TASK_ID} + offset=${RETRY_OFFSET})/${NUM_TASKS}"
echo "[INFO] Snapshot: ${SNAP}, DTM: ${DTM}"
echo "[INFO] GID file: ${GID_FILE} ($(wc -l < "${GID_FILE}") gids)"
echo "[INFO] Hostname: $(hostname)"

cd "${PIPELINE_DIR}"
PYTHON="$HOME/.conda/envs/astro/bin/python3"

"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --dtm "${DTM}" \
    --gid-file "${GID_FILE}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --colt-exe "${COLT_EXE}" \
    --verbose

echo "[DONE] Task ${TASK_ID} completed"
