#!/bin/bash
#SBATCH --job-name=bench_small
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4000
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/yuanbian/project/LyC/logs/bench_small_%j.log

# Benchmark COLT wall time for halos with 1-9 stars.
# Tests 2 random halos per n_stars value (1,2,...,9) = 18 halos total.
#
# Usage:
#   sbatch benchmark_small_halos.slurm
#   sbatch --export=ALL,SNAP=121 benchmark_small_halos.slurm

set -euo pipefail

SNAP="${SNAP:-121}"

source /etc/profile.d/modules.sh 2>/dev/null || true
source ~/colt/colt_env.sh 2>/dev/null || true

export HDF5_USE_FILE_LOCKING=FALSE
PYTHON="$HOME/.conda/envs/astro/bin/python3"
SCRIPT_DIR="$HOME/project/LyC/code/pipeline"

echo "=== Benchmark small halos (1-9 stars) ==="
echo "SNAP=${SNAP}, JOBID=${SLURM_JOB_ID:-local}, HOST=$(hostname)"
echo "Start: $(date)"
echo ""

${PYTHON} "${SCRIPT_DIR}/benchmark_small_halos.py" \
    --snap "${SNAP}" \
    --n-samples 10 \
    --dtm auto

echo ""
echo "End: $(date)"
