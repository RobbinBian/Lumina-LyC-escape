#!/bin/bash
#SBATCH --job-name=lyc_fig_refresh
#SBATCH --output=/orcd/home/002/yuanbian/project/LyC/figures/post_recovery_refresh_20260920/job_%A_%a.log
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --array=0-16%3

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
cd /orcd/home/002/yuanbian/project/LyC/code/analysis
tasks=(structure emissivity absorption dust sweep concentration fig56 uv atlas photon_density fesc_distribution bh environment spectra angular sightline showcase)
if [[ "${1:-}" == "sources" ]]; then
    tasks=(source_066 source_074 source_086 source_092 source_102 source_106 source_111 source_116 source_121)
    task="${tasks[$SLURM_ARRAY_TASK_ID]}"
else
    task="${1:-${tasks[$SLURM_ARRAY_TASK_ID]}}"
fi
exec "$HOME/.conda/envs/astro/bin/python" -u refresh_post_recovery_figures.py "$task"
