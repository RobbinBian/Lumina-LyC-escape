#!/bin/bash
#SBATCH --job-name=phase2r
#SBATCH --output=/orcd/home/002/yuanbian/project/LyC/logs/phase2r_%x_%A_%a.out
#SBATCH --error=/orcd/home/002/yuanbian/project/LyC/logs/phase2r_%x_%A_%a.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=11:45:00
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
cd /orcd/home/002/yuanbian/project/LyC/figures/agn_mode_exploration
phase_python=/home/yuanbian/.conda/envs/astro/bin/python3
phase_stage=${1:?stage required}
if [[ "$phase_stage" == render ]]; then
    "$phase_python" -u phase_2r200.py merge
    "$phase_python" -u plot_phase_triptych_2r200.py
else
    "$phase_python" -u phase_2r200.py "$phase_stage" --part "${SLURM_ARRAY_TASK_ID:-0}" --workers "${SLURM_CPUS_PER_TASK:-8}"
fi
