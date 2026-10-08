#!/bin/bash
#SBATCH --job-name=bench_colt
#SBATCH --output=/home/yuanbian/project/LyC/logs/benchmark_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/benchmark_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=04:00:00
#SBATCH --export=ALL

# =============================================================================
# Benchmark: OMP scaling + MPI+OMP for massive halo COLT runs.
#
# Total CPUs = ntasks-per-node(4) * cpus-per-task(4) = 16
# OMP scaling: 2, 4, 8, 16 threads (single rank)
# MPI test: 4 ranks x 4 threads
#
# Usage:
#   sbatch --export=ALL,SNAP=121,GID=4 benchmark_massive.slurm
#   sbatch --export=ALL,SNAP=121,GID=4,OMP_ONLY=1 benchmark_massive.slurm
#   sbatch --export=ALL,SNAP=121,GID=4,MPI_ONLY=1 benchmark_massive.slurm
# =============================================================================

set -euo pipefail

SNAP=${SNAP:?'Error: SNAP not set. Use: sbatch --export=ALL,SNAP=121,GID=4 benchmark_massive.slurm'}
GID=${GID:?'Error: GID not set. Use: sbatch --export=ALL,SNAP=121,GID=4 benchmark_massive.slurm'}
MPI_RANKS=${MPI_RANKS:-4}
TOTAL_CPUS=${TOTAL_CPUS:-16}

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules (best effort; may not work on all compute nodes)
. /etc/profile.d/modules.sh 2>/dev/null || true
source ~/colt/colt_env.sh 2>/dev/null || true

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

echo "[BENCH] Job ID: ${SLURM_JOB_ID}"
echo "[BENCH] Hostname: $(hostname)"
echo "[BENCH] SLURM CPUs: ntasks=${SLURM_NTASKS:-?} x cpus_per_task=${SLURM_CPUS_PER_TASK:-?}"
echo "[BENCH] Effective total CPUs: ${TOTAL_CPUS}"
echo "[BENCH] Snap: ${SNAP}, GID: ${GID}"

cd "${PIPELINE_DIR}"

# Use conda astro env (has mpire, h5py, numpy, etc.)
PYTHON="$HOME/.conda/envs/astro/bin/python3"

# Build flags
FLAGS="--total-cpus ${TOTAL_CPUS} --mpi-ranks ${MPI_RANKS} --keep-output"

[[ "${OMP_ONLY:-0}" -eq 1 ]] && FLAGS="${FLAGS} --omp-only"
[[ "${MPI_ONLY:-0}" -eq 1 ]] && FLAGS="${FLAGS} --mpi-only"

echo "[BENCH] Running: ${PYTHON} benchmark_massive.py --snap ${SNAP} --gid ${GID} ${FLAGS}"

"${PYTHON}" benchmark_massive.py \
    --snap "${SNAP}" \
    --gid "${GID}" \
    ${FLAGS}

echo "[BENCH] Benchmark complete."
