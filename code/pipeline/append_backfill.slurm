#!/bin/bash
#SBATCH --job-name=append_bf
#SBATCH --output=/home/yuanbian/project/LyC/logs/append_bf_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/append_bf_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
# Merge backfill partials into the production catalogs (both variants),
# verifying each merge against the auto-kept .pre_backfill_bak before
# declaring success.  Chain mstars + corr behind this with afterok.
#
# Usage: sbatch --export=ALL,SNAP=36 append_backfill.slurm
#        optional: SIMPATH=... (snap24 mirror dir)

set -euo pipefail
SNAP=${SNAP:?"set SNAP"}
SNAP3=$(printf '%03d' "$SNAP")
PIPE="$HOME/project/LyC/code/pipeline"
PY="$HOME/.conda/envs/astro/bin/python3"
CATS=/orcd/pool/008/yuanbian/LyC/catalogs
GIDFILE="$HOME/project/LyC/tables_backfill/backfill_gids_snap${SNAP3}.txt"
SIMPATH_ARG=""
[[ -n "${SIMPATH:-}" ]] && SIMPATH_ARG="--simpath ${SIMPATH}"

for VAR in dtm dustfree; do
    echo "[append_bf] snap=$SNAP variant=$VAR start $(date) on $(hostname)"
    "$PY" "$PIPE/append_backfill_partials.py" \
        --snap "$SNAP" --variant "$VAR" $SIMPATH_ARG
    if [[ -f "$CATS/ion_${SNAP3}_${VAR}.hdf5.pre_backfill_bak" ]]; then
        echo "[append_bf] verifying $VAR merge ..."
        "$PY" "$PIPE/verify_backfill_append.py" \
            "$CATS/ion_${SNAP3}_${VAR}.hdf5" \
            "$CATS/ion_${SNAP3}_${VAR}.hdf5.pre_backfill_bak" \
            "$CATS/partial_snap${SNAP3}_${VAR}" \
            "$GIDFILE"
    else
        echo "[append_bf] no backup found for $VAR; append was likely a no-op, skipping verify"
    fi
done
echo "[append_bf] snap=$SNAP done $(date)"
