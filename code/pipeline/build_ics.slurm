#!/bin/bash
#SBATCH --job-name=build_ics
#SBATCH --output=/home/yuanbian/project/LyC/logs/build_ics_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/build_ics_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1446]
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --array=0-445
#SBATCH --export=ALL

# =============================================================================
# Pre-build COLT IC files for a snapshot (run before concurrent DTM+dustfree)
#
# Usage:
#   sbatch --export=ALL,SNAP=121 build_ics.slurm
#
# After this completes, run both DTM and dustfree pipelines with KEEP_ICS=1:
#   sbatch --export=ALL,SNAP=121,DTM=auto,KEEP_ICS=1 pipeline_halo.slurm
#   sbatch --export=ALL,SNAP=121,DTM=0,KEEP_ICS=1 pipeline_halo.slurm
#
# After both pipelines finish, delete ICs:
#   rm -rf /home/yuanbian/orcd/pool/LyC/ics/snap$(printf '%03d' $SNAP)/
# =============================================================================

set -euo pipefail

SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=121 build_ics.slurm"}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

# Round-robin task assignment
TASK_ID="${SLURM_ARRAY_TASK_ID}"
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${SLURM_ARRAY_TASK_COUNT}}"

echo "[INFO] Job array task: ${TASK_ID} / ${NUM_TASKS}"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] Hostname: $(hostname)"

cd "${PIPELINE_DIR}"

PYTHON="$HOME/.conda/envs/astro/bin/python3"

"${PYTHON}" build_ics.py \
    --snap "${SNAP}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --verbose

echo "[DONE] Task ${SLURM_ARRAY_TASK_ID} completed"
