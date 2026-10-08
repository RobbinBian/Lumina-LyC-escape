#!/bin/bash
#SBATCH --job-name=fig12supp
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig12_supplement_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig12_supplement_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=3000
#SBATCH --time=12:00:00
#SBATCH --export=ALL

# Stratified low/intermediate-mass sightline-map supplement for Fig. 12.
#
# Example:
#   sbatch --array=0-127 --export=ALL,SNAP=036,NUM_TASKS=128 fig12_supplement.slurm
#   sbatch --array=0-127 --export=ALL,SNAP=057,NUM_TASKS=128 fig12_supplement.slurm
#   sbatch --array=0-127 --export=ALL,SNAP=080,NUM_TASKS=128 fig12_supplement.slurm
#   sbatch --array=0-127 --export=ALL,SNAP=121,NUM_TASKS=128 fig12_supplement.slurm

set -euo pipefail

SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=036,NUM_TASKS=128"}
NUM_TASKS=${NUM_TASKS:?"set NUM_TASKS to match the array length"}
DTM=${DTM:-auto}
N_PARALLEL=${N_PARALLEL:-1}
COLT_EXE=${COLT_EXE:-/orcd/home/002/yuanbian/colt/colt_nompi_live}

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
SUPP_TABLES="/home/yuanbian/orcd/pool/LyC/tables_fig12_supplement"
GID_FILE="${SUPP_TABLES}/fig12_supplement_snap${SNAP}_gids.txt"

. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE
export OMPI_MPIRUN="/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/bin/mpirun"

echo "[INFO] Fig12 supplement snap=${SNAP} task=${SLURM_ARRAY_TASK_ID}/${NUM_TASKS}"
echo "[INFO] GID file: ${GID_FILE} ($(wc -l < "${GID_FILE}") gids)"
echo "[INFO] DTM=${DTM} N_PARALLEL=${N_PARALLEL} COLT_EXE=${COLT_EXE} host=$(hostname)"

cd "${PIPELINE_DIR}"
PYTHON="$HOME/.conda/envs/astro/bin/python3"

"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --dtm "${DTM}" \
    --gid-file "${GID_FILE}" \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --n-parallel "${N_PARALLEL}" \
    --colt-exe "${COLT_EXE}" \
    --force-detailed-output \
    --tables-dir "${SUPP_TABLES}" \
    --catalogs-dir /home/yuanbian/orcd/pool/LyC/catalogs_fig12_supplement \
    --output-dir /home/yuanbian/orcd/pool/LyC/output_fig12_supplement \
    --config-dir /home/yuanbian/project/LyC/run_configs_fig12_supplement \
    --verbose

echo "[DONE] Fig12 supplement snap=${SNAP} task=${SLURM_ARRAY_TASK_ID}"
