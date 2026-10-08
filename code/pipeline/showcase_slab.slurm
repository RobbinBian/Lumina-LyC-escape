#!/bin/bash
#SBATCH --job-name=slab
#SBATCH --output=/home/yuanbian/project/LyC/logs/slab_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/slab_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
# Usage: sbatch --export=ALL,SNAP=111 showcase_slab.slurm
# Optional: WINDOWS="name:cx:cy:size:npix[:depth[:zc]] ..." (space separated,
#           each becomes one --window), TAG=xxx (--cache-tag, writes a new
#           file instead of overwriting), CENTER=frac (--center, slab centre
#           as a box fraction; pin it to reproduce an existing cache exactly).
set -euo pipefail
SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=111"}
DEPTH=${DEPTH:-20}
NPIX=${NPIX:-4096}
WINDOWS=${WINDOWS:-}
TAG=${TAG:-}
CENTER=${CENTER:-}
EXTRA=()
for w in $WINDOWS; do EXTRA+=(--window "$w"); done
if [ -n "$TAG" ]; then EXTRA+=(--cache-tag "$TAG"); fi
if [ -n "$CENTER" ]; then EXTRA+=(--center "$CENTER"); fi
cd "$HOME/project/LyC"
echo "[slab] snap=$SNAP depth=$DEPTH npix=$NPIX tag=$TAG center=$CENTER windows=$WINDOWS start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/analysis/make_showcase_slab.py \
    --snap "$SNAP" --depth-cmpc "$DEPTH" --npix "$NPIX" "${EXTRA[@]}"
echo "[slab] done $(date)"
