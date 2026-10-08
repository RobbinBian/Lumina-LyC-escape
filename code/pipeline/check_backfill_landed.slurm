#!/bin/bash
#SBATCH --job-name=chklanded
#SBATCH --output=/home/yuanbian/project/LyC/logs/chklanded_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/chklanded_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[chklanded] start $(date) on $(hostname)"
"$PY" check_backfill_landed.py 24 36 57 74 92 97 111 116 121 126
echo "[chklanded] done $(date)"
