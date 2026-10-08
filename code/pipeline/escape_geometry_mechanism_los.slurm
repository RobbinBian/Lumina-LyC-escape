#!/bin/bash
#SBATCH --job-name=geomlos
#SBATCH --output=/home/yuanbian/project/LyC/logs/escape_geometry_los_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/escape_geometry_los_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem-per-cpu=6000
#SBATCH --time=12:00:00
#SBATCH --export=ALL

set -euo pipefail

SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=092,NUM_TASKS=128"}
NUM_TASKS=${NUM_TASKS:?"set NUM_TASKS to match the array length"}
TASK_ID=${SLURM_ARRAY_TASK_ID}
MAX_HALOS=${MAX_HALOS:-}
MAX_SOURCES=${MAX_SOURCES:-128}
SOURCE_WEIGHT_FRACTION=${SOURCE_WEIGHT_FRACTION:-0.95}

PYTHON="$HOME/.conda/envs/astro/bin/python3"
SCRIPT="/home/yuanbian/project/LyC/code/analysis/build_escape_geometry_mechanism_cache.py"

echo "[INFO] escape geometry LOS snap=${SNAP} task=${TASK_ID}/${NUM_TASKS}"
echo "[INFO] max_sources=${MAX_SOURCES} source_weight_fraction=${SOURCE_WEIGHT_FRACTION} max_halos=${MAX_HALOS:-none}"
echo "[INFO] host=$(hostname) start=$(date -Is)"

args=(
    "${SCRIPT}"
    --mode los
    --snap "${SNAP}"
    --task-id "${TASK_ID}"
    --num-tasks "${NUM_TASKS}"
    --max-sources "${MAX_SOURCES}"
    --source-weight-fraction "${SOURCE_WEIGHT_FRACTION}"
)

if [[ -n "${MAX_HALOS}" ]]; then
    args+=(--max-halos "${MAX_HALOS}")
fi

"${PYTHON}" "${args[@]}"

echo "[DONE] escape geometry LOS snap=${SNAP} task=${TASK_ID} end=$(date -Is)"
