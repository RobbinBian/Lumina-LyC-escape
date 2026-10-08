#!/bin/bash
#SBATCH --job-name=fig00b_box
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig00b_box_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig00b_box_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --export=ALL

# =============================================================================
# Intermediate-scale ray-traced panel for fig00b: a box around the two showcase
# halos holding all the gas, not just their FoF members, so the HII regions can
# be seen meeting the neutral island.
#
#   stage 1  stream the snapshot and build a box IC   (~4 TB of reads)
#   stage 2  run COLT !projections on it
#
# Usage:  sbatch fig00b_box_projection.slurm
#         HALF_WIDTH=6.0 sbatch fig00b_box_projection.slurm
# =============================================================================

set -euo pipefail

SNAP="${SNAP:-111}"
HALF_WIDTH="${HALF_WIDTH:-6.0}"
TAG="${TAG:-island}"
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
CONFIG_DIR="$HOME/project/LyC/run_configs_fig00b_proj"
WORK_DIR="/home/yuanbian/orcd/pool/LyC/fig00b_proj"
COLT_EXE="${COLT_EXE:-/home/yuanbian/colt/colt_nompi}"
PYTHON="${PYTHON:-$HOME/.conda/envs/astro/bin/python}"

source /home/yuanbian/colt/colt_env.sh

export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

echo "[INFO] Host: $(hostname)"
echo "[INFO] Snapshot: ${SNAP}  half-width: ${HALF_WIDTH} cMpc  tag: ${TAG}"

cd "${PIPELINE_DIR}"

IC_PATH="${WORK_DIR}/ics/snap$(printf '%03d' "${SNAP}")/colt_$(printf '%03d' "${SNAP}")_box_${TAG}.hdf5"

if [[ -f "${IC_PATH}" ]]; then
    echo "[STAGE 1] IC exists, skipping: ${IC_PATH}"
else
    echo "[STAGE 1] building box IC (streams the full snapshot, expect ~1 h)"
    "${PYTHON}" make_fig00b_box_ic.py --snap "${SNAP}" \
        --half-width-cmpc "${HALF_WIDTH}" --tag "${TAG}"
fi

OUTPUT_BASE="fig00b_proj_s$(printf '%03d' "${SNAP}")_box_${TAG}"
CONFIG="${CONFIG_DIR}/config_${OUTPUT_BASE}.yaml"
mkdir -p "${CONFIG_DIR}" "${WORK_DIR}/output"

cat > "${CONFIG}" <<EOF
--- !projections              # Ray-based projections module

# Intermediate-scale box around the two fig00b showcase halos.
# Written by fig00b_box_projection.slurm.

init_file: ${IC_PATH}

output_dir: ${WORK_DIR}/output
output_base: ${OUTPUT_BASE}

cosmological: true

# The IC carries no internal energy: temperature does not enter a projection,
# and reading it would have meant streaming another 795 GB.
constant_temperature: 1e4

field_weight_pairs:
  - [x_HI, n_H]

poly_cameras: eight
n_pixels: 1024
EOF

echo "[STAGE 2] running COLT projections"
echo "[colt] ${CONFIG}"
"${COLT_EXE}" "${CONFIG}"

echo "[DONE] fig00b box projection complete"
