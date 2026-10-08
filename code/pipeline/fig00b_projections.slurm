#!/bin/bash
#SBATCH --job-name=fig00b_proj
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig00b_proj_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig00b_proj_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem-per-cpu=8000
#SBATCH --time=04:00:00
#SBATCH --export=ALL

# =============================================================================
# Ray-traced projections for the two fig00b showcase halos.
#
#   stage 1  build one COLT IC per halo from the snap 111 snapshot
#   stage 2  write one !projections config per halo
#   stage 3  run COLT's ray-based projections module on each
#
# Output lands in /home/yuanbian/orcd/pool/LyC/fig00b_proj/output as
# fig00b_proj_s111_g{GID}.hdf5, holding proj_xHI_nH and proj_nH_sum for
# eight cameras.  plot_showcase_neutral_island.py reads those directly.
#
# Usage:  sbatch fig00b_projections.slurm
#         SNAP=111 GIDS="340031 270179" sbatch fig00b_projections.slurm
# =============================================================================

set -euo pipefail

SNAP="${SNAP:-111}"
GIDS="${GIDS:-340031 270179}"
WIDTH_CMPC="${WIDTH_CMPC:-0.150}"
SUFFIX="${SUFFIX:-}"
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
CONFIG_DIR="$HOME/project/LyC/run_configs_fig00b_proj"
COLT_EXE="${COLT_EXE:-/home/yuanbian/colt/colt_nompi}"
PYTHON="${PYTHON:-$HOME/.conda/envs/astro/bin/python}"

# Hardcoded toolchain paths rather than `module load`: the module system is not
# reliable on the compute nodes and the first submission died on it.
source /home/yuanbian/colt/colt_env.sh

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

echo "[INFO] Host: $(hostname)"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] GIDs: ${GIDS}"
echo "[INFO] COLT: ${COLT_EXE}"
echo "[INFO] OMP_NUM_THREADS: ${OMP_NUM_THREADS}"

cd "${PIPELINE_DIR}"

echo "[STAGE 1+2] building ICs and writing configs"
"${PYTHON}" make_fig00b_projections.py --snap "${SNAP}" --gids ${GIDS} \
    --image-width-cmpc "${WIDTH_CMPC}" --suffix "${SUFFIX}"

echo "[STAGE 3] running COLT projections"
for GID in ${GIDS}; do
    CONFIG="${CONFIG_DIR}/config_fig00b_proj_s$(printf '%03d' "${SNAP}")_g${GID}${SUFFIX}.yaml"
    if [[ ! -f "${CONFIG}" ]]; then
        echo "[ERROR] missing config ${CONFIG}" >&2
        exit 1
    fi
    echo "[colt] ${CONFIG}"
    "${COLT_EXE}" "${CONFIG}"
    echo "[colt] done g${GID}"
done

echo "[DONE] fig00b projections complete"
