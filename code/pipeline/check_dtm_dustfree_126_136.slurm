#!/bin/bash
#SBATCH --job-name=chkdtm126136
#SBATCH --output=/home/yuanbian/project/LyC/logs/chkdtm126136_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/chkdtm126136_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[chkdtm] start $(date) on $(hostname)"
"$PY" check_dtm_dustfree.py 126 136
echo "[chkdtm] done $(date)"
