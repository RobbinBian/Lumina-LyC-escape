#!/bin/bash
#SBATCH --job-name=mstars
#SBATCH --output=/home/yuanbian/project/LyC/logs/mstars_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/mstars_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
# Usage: sbatch --export=ALL,SNAPS="126 136",VARIANTS="dtm" recompute_mstars.slurm
#        optional: SIMPATH=... (e.g. snap24 mirror dir)
set -euo pipefail
SNAPS=${SNAPS:?"set SNAPS, e.g. --export=ALL,SNAPS='126 136',VARIANTS='dtm'"}
VARIANTS=${VARIANTS:-"dtm dustfree"}
SIMPATH_ARG=""
[[ -n "${SIMPATH:-}" ]] && SIMPATH_ARG="--simpath ${SIMPATH}"
cd "$HOME/project/LyC"
echo "[mstars] snaps=$SNAPS variants=$VARIANTS start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/pipeline/recompute_mstars_parttype4.py \
    --snaps $SNAPS --variants $VARIANTS $SIMPATH_ARG
echo "[mstars] done $(date)"
