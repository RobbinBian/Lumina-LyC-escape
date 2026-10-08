#!/bin/bash
#SBATCH --job-name=val_daemon
#SBATCH --output=/home/yuanbian/project/LyC/logs/validate_daemon_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/validate_daemon_%j.err
#SBATCH --partition=ou_mki,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=16G
#SBATCH --time=04:00:00

# =============================================================================
# Daemon mode validation test
#
# Processes N halos twice (subprocess vs daemon), compares results,
# monitors daemon memory.
#
# Usage:
#   sbatch validate_daemon.slurm
#   sbatch --export=ALL,N_HALOS=1000 validate_daemon.slurm
# =============================================================================

set -euo pipefail

N_HALOS=${N_HALOS:-500}
SNAP=${SNAP:-121}
OFFSET=${OFFSET:-100000}

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE

echo "[VALIDATE] Hostname: $(hostname)"
echo "[VALIDATE] CPUs: ${SLURM_CPUS_PER_TASK}"
echo "[VALIDATE] Memory: ${SLURM_MEM_PER_NODE:-unknown} MB"
echo "[VALIDATE] Snap: ${SNAP}, N_HALOS: ${N_HALOS}, OFFSET: ${OFFSET}"
echo "[VALIDATE] Start time: $(date)"
echo ""

cd "${PIPELINE_DIR}"
PYTHON="$HOME/.conda/envs/astro/bin/python3"

"${PYTHON}" -u validate_daemon.py \
    --snap "${SNAP}" \
    --n-halos "${N_HALOS}" \
    --offset "${OFFSET}" \
    --output "/tmp/daemon_validation_results_${SLURM_JOB_ID}.json"

# Copy results to persistent storage
cp "/tmp/daemon_validation_results_${SLURM_JOB_ID}.json" \
   "$HOME/project/LyC/logs/daemon_validation_results_${SLURM_JOB_ID}.json" 2>/dev/null || true

echo ""
echo "[VALIDATE] End time: $(date)"
