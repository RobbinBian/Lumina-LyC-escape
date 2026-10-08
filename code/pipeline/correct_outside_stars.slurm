#!/bin/bash
#SBATCH --job-name=corr_outside
#SBATCH --output=/home/yuanbian/project/LyC/logs/correct_outside_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/correct_outside_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
# Usage: sbatch --export=ALL,SNAP=116,DTM=both correct_outside_stars.slurm
#        optional: SIMPATH=... (e.g. snap24 mirror dir)

set -euo pipefail
SNAP=${SNAP:?"set SNAP"}
DTM=${DTM:-both}
SIMPATH_ARG=""
[[ -n "${SIMPATH:-}" ]] && SIMPATH_ARG="--simpath ${SIMPATH}"

echo "[corr] snap=$SNAP dtm=$DTM start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" \
    "$HOME/project/LyC/code/pipeline/correct_outside_stars.py" \
    --snap "$SNAP" --dtm "$DTM" $SIMPATH_ARG
echo "[corr] done $(date)"
