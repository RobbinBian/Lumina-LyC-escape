#!/bin/bash
#SBATCH --job-name=diag2
#SBATCH --output=/home/yuanbian/project/LyC/logs/diag2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/diag2_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=2:00:00
# Reproduce a colt_rc:-6 crash via the real pipeline call path
# (process_one_halo), generously resourced (16 dedicated CPUs, 180G) to
# rule out resource contention as the cause.
set -uo pipefail
cd "$HOME/project/LyC/code/pipeline"
echo "[diag2] start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" diagnose_giant_crash2.py --snap 116 --gid 545 --threads 16 \
    --colt-exe /home/yuanbian/colt/colt_nompi
echo "[diag2] exit=$? $(date)"
