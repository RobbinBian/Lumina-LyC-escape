#!/bin/bash
#SBATCH --job-name=diag_crash
#SBATCH --output=/home/yuanbian/project/LyC/logs/diag_crash_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/diag_crash_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=4:00:00
# Reproduce a colt_rc:-6 crash on a representative massive-halo failure
# (snap 116, gid 545: ~29K stars, ~54K gas cells, median-sized among the
# 386 colt_rc:-6 failures at this snapshot) to capture the real error text.
# Usage: sbatch diagnose_giant_crash.slurm
set -uo pipefail
SNAP=116
GID=545
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"

echo "=== [1/2] build IC for snap=$SNAP gid=$GID $(date) ==="
"$PY" build_ics.py --snap "$SNAP" --start-idx 545 --end-idx 546 -v
IC_PATH="/home/yuanbian/orcd/pool/LyC/ics/colt_${SNAP}_g${GID}.hdf5"
ls -la "$IC_PATH" 2>&1 || echo "[WARN] IC file not found at expected path, listing dir:"
ls /home/yuanbian/orcd/pool/LyC/ics/ | grep "_g${GID}\." || true

echo "=== [2/2] run COLT directly (no daemon) on gid=$GID, full stderr captured $(date) ==="
"$PY" run_colt.py --snap "$SNAP" --gid "$GID" -v
echo "=== run_colt.py exit code: $? ==="
echo "=== done $(date) ==="
