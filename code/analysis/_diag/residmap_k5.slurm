#!/bin/bash
#SBATCH --job-name=residmap_k5
#SBATCH --output=/home/yuanbian/project/LyC/logs/residmap_k5_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/residmap_k5_%A_%a.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-5
set -euo pipefail
SNAPS=(57 74 86 97 111 121)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
"$HOME/.conda/envs/astro/bin/python" -u _diag/build_resid_maps.py --snap ${SNAP} --kernel-cmpc 5
