#!/bin/bash
#SBATCH --job-name=haloaudit
#SBATCH --output=/orcd/home/002/yuanbian/project/LyC/figures/halo_selection_verification_20260909/reconciliation_particles_%j.out
#SBATCH --error=/orcd/home/002/yuanbian/project/LyC/figures/halo_selection_verification_20260909/reconciliation_particles_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /orcd/home/002/yuanbian/project/LyC
/home/yuanbian/.conda/envs/astro/bin/python code/analysis/audit_halo_selection_reconciliation.py --particles-all --workers 16
