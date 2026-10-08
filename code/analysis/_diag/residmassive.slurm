#!/bin/bash
#SBATCH --job-name=residmassive
#SBATCH --output=/home/yuanbian/project/LyC/logs/residmassive_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/residmassive_%A_%a.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb,ou_mki
#SBATCH --constraint=rocky8
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
set -euo pipefail
SNAPS=(74 92 111 121)
SNAP=${SNAPS[$SLURM_ARRAY_TASK_ID]}
export LD_LIBRARY_PATH=$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}
cd "$HOME/project/LyC/code/analysis"
PY="$HOME/.conda/envs/astro/bin/python"
for K in 20 30; do
  $PY -u _diag/_diag_resid_by_mass.py --snap ${SNAP} --kernel-cmpc $K \
      --mass-edges 11 16 10.5 16 10 11 8 16
done
