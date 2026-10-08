#!/bin/bash
#SBATCH --job-name=colt_rt
#SBATCH --output=/home/yuanbian/project/LyC/logs/colt_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/colt_%A_%a.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=24:00:00
#SBATCH --array=0-318
#SBATCH --export=ALL

# =============================================================================
# SLURM Array Job for Running COLT Radiative Transfer
#
# Prerequisites:
#   1. step1 (select halos) completed
#   2. step2 (build ICs) completed
#   3. step2c (compute L) completed and merged -> runlist_snap{SNAP}_step3.tsv
#
# Usage:
#   1. Adjust --array range (or use submit_pipeline.sh for auto-calculation)
#   2. Submit: sbatch --export=ALL,SNAP=112 run_colt.slurm
# =============================================================================

set -euo pipefail

# Configuration (SNAP passed via environment, e.g. sbatch --export=ALL,SNAP=112)
SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=112 run_colt.slurm"}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules for COLT runtime
. /etc/profile.d/modules.sh
module purge
module load gcc/11.2.0 openmpi/4.1.2 hdf5/1.10.5-cxx gsl/2.5

# Environment
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export OMPI_MCA_pmix=^slurm
export PMIX_MCA_gds=hash

# Parallel COLT: run N_PARALLEL COLT processes per task, each with fewer OMP threads.
# Total threads = N_PARALLEL * (CPUS_PER_TASK / N_PARALLEL) = CPUS_PER_TASK.
# Override: N_PARALLEL=8 sbatch ... run_colt.slurm
N_PARALLEL=${N_PARALLEL:-4}

# Round-robin task assignment for better load balancing
# NUM_TASKS_OVERRIDE is set by submit_pipeline.sh for batched submissions.
TASK_ID="${SLURM_ARRAY_TASK_ID}"
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${SLURM_ARRAY_TASK_COUNT}}"

echo "[INFO] Host: $(hostname)"
echo "[INFO] Job array task: ${TASK_ID} / ${NUM_TASKS}"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] OMP_NUM_THREADS: ${OMP_NUM_THREADS}"
echo "[INFO] N_PARALLEL: ${N_PARALLEL}"
echo "[INFO] Assignment: round-robin (halos ${TASK_ID}, $((TASK_ID + NUM_TASKS)), $((TASK_ID + 2*NUM_TASKS)), ...)"

cd "${PIPELINE_DIR}"

python run_colt.py \
    --snap "${SNAP}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --n-parallel "${N_PARALLEL}" \
    --verbose

echo "[DONE] Task ${SLURM_ARRAY_TASK_ID} completed"