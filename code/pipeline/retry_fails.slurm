#!/bin/bash
#SBATCH --job-name=retry_fails
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/retry_%A_%a.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/retry_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=8000
#SBATCH --time=04:00:00
#SBATCH --array=0-644
#SBATCH --export=ALL

# Targeted retry for known-fail halos.
# Each task processes exactly one gid from the fail list.
# Usage: sbatch --export=ALL,SNAP=121,DTM=both retry_fails.slurm

SNAP=${SNAP:?"Error: SNAP not set"}
DTM=${DTM:-both}
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
FAIL_LIST="$HOME/project/LyC/tables/fail_gids_snap${SNAP}.txt"

. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MPIRUN="/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/bin/mpirun"

# Explicit COLT_EXE: this script bypasses pipeline_halo.slurm's env-based
# override, so without this it silently falls back to config.py's default.
# See config.py COLT_EXE comment for why that matters.
COLT_EXE=${COLT_EXE:-"$HOME/colt/colt_nompi"}
COLT_EXE_ARG="--colt-exe ${COLT_EXE}"

# Read gid for this array task (1-indexed for sed)
GID=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "${FAIL_LIST}")
if [[ -z "${GID}" ]]; then
    echo "[ERROR] No gid at index ${SLURM_ARRAY_TASK_ID} in ${FAIL_LIST}"
    exit 1
fi

echo "[INFO] Array task ${SLURM_ARRAY_TASK_ID}: retrying gid=${GID}, snap=${SNAP}, dtm=${DTM}"
echo "[INFO] Hostname: $(hostname)"

PYTHON="$HOME/.conda/envs/astro/bin/python3"
cd "${PIPELINE_DIR}"

"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --dtm "${DTM}" \
    --gid "${GID}" \
    ${COLT_EXE_ARG} \
    --verbose &
PY_PID=$!
wait $PY_PID || true

echo "[DONE] gid=${GID} (array=${SLURM_ARRAY_TASK_ID})"
