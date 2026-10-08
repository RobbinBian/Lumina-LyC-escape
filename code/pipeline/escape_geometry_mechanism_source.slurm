#!/bin/bash
#SBATCH --job-name=geomsrc
#SBATCH --output=/home/yuanbian/project/LyC/logs/escape_geometry_source_%A.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/escape_geometry_source_%A.err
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

SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=092"}
MAX_HALOS=${MAX_HALOS:-}

PYTHON="$HOME/.conda/envs/astro/bin/python3"
SCRIPT="/home/yuanbian/project/LyC/code/analysis/build_escape_geometry_mechanism_cache.py"

echo "[INFO] escape/source geometry cache snap=${SNAP}"
echo "[INFO] max_halos=${MAX_HALOS:-none} host=$(hostname) start=$(date -Is)"

args=("${SCRIPT}" --mode escape-source --snaps "${SNAP}" --force)
if [[ -n "${MAX_HALOS}" ]]; then
    args+=(--max-halos "${MAX_HALOS}")
fi

"${PYTHON}" "${args[@]}"

echo "[DONE] escape/source geometry cache snap=${SNAP} end=$(date -Is)"
