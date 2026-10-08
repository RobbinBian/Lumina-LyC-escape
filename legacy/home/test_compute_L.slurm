#!/bin/bash
#SBATCH --job-name=compute_L
#SBATCH --output=/home/yuanbian/project/LyC/logs/compute_L_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/compute_L_%A_%a.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=02:00:00
#SBATCH --array=0-318
#SBATCH --export=ALL

# =============================================================================
# SLURM Array Job for Computing Angular Momentum Vectors
#
# Each task processes HALOS_PER_TASK halos from the step1 runlist.
# After all tasks complete, run with --merge to combine results:
#   python compute_L.py --snap 127 --merge
#
# Usage:
#   1. Ensure step1 has completed (runlist_snap127.tsv exists)
#   2. Adjust SNAP and HALOS_PER_TASK below
#   3. Adjust --array range: ceil(N_halos / HALOS_PER_TASK) - 1
#   4. Submit: sbatch compute_L.slurm
# =============================================================================

set -euo pipefail

# Configuration (SNAP passed via environment, e.g. sbatch --export=ALL,SNAP=112)
SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=112 compute_L.slurm"}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules (need HDF5 for reading snapshots)
. /etc/profile.d/modules.sh
module purge
module load gcc/11.2.0 openmpi/4.1.2 hdf5/1.10.5-cxx

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

# Round-robin task assignment for better load balancing
# NUM_TASKS_OVERRIDE can be set when re-submitting individual tasks:
#   sbatch --export=ALL,SNAP=36,NUM_TASKS_OVERRIDE=58 --array=48,49 compute_L.slurm
TASK_ID="${SLURM_ARRAY_TASK_ID}"
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${SLURM_ARRAY_TASK_COUNT}}"

echo "[INFO] Host: $(hostname)"
echo "[INFO] Job array task: ${TASK_ID} / ${NUM_TASKS}"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] Assignment: round-robin (halos ${TASK_ID}, $((TASK_ID + NUM_TASKS)), $((TASK_ID + 2*NUM_TASKS)), ...)"

cd "${PIPELINE_DIR}"

# Build command
CMD=(python compute_L.py
    --snap "${SNAP}"
    --task-id "${TASK_ID}"
    --num-tasks "${NUM_TASKS}"
    --verbose)

# If INPUT_RUNLIST is set (e.g. from step2b filter), pass it through
if [[ -n "${INPUT_RUNLIST:-}" ]]; then
    echo "[INFO] Using filtered runlist: ${INPUT_RUNLIST}"
    CMD+=(--input-runlist "${INPUT_RUNLIST}")
fi

"${CMD[@]}"

echo "[DONE] Task ${SLURM_ARRAY_TASK_ID} completed"