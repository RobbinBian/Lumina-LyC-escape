#!/bin/bash
#SBATCH --job-name=muv
#SBATCH --output=/home/yuanbian/project/LyC/logs/muv_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/muv_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
# Usage: sbatch --export=ALL,SNAP=126 muv_catalog.slurm
#        optional: SIMPATH=... (e.g. a mirror dir for a misaligned snap)
set -euo pipefail
SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=126"}
SIMPATH_ARG=""
[[ -n "${SIMPATH:-}" ]] && SIMPATH_ARG="--simpath ${SIMPATH}"
cd "$HOME/project/LyC"
echo "[muv] snap=$SNAP start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/analysis/compute_group_uv_luminosity.py \
    --snap "$SNAP" $SIMPATH_ARG
echo "[muv] done $(date)"
