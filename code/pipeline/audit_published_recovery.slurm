#!/bin/bash
#SBATCH --job-name=rt_recovery_audit
#SBATCH --partition=mit_normal
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -euo pipefail
ROOT=/orcd/home/002/yuanbian/project/LyC
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cd "$ROOT"
exec "$HOME/.conda/envs/astro/bin/python" -u code/pipeline/audit_published_recovery.py \
    --root "$ROOT" --catalogs /orcd/pool/008/yuanbian/LyC/catalogs_newgc \
    --campaign "$ROOT/figures/rt_recovery_20260918_merge" \
    --parent "$ROOT/figures/rt_recovery_20260917/manifest.json"
