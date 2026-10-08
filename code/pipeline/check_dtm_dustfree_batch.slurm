#!/bin/bash
#SBATCH --job-name=chkdtmbatch
#SBATCH --output=/home/yuanbian/project/LyC/logs/chkdtmbatch_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/chkdtmbatch_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=48G
#SBATCH --time=6:00:00
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[chkdtmbatch] start $(date) on $(hostname)"
"$PY" check_dtm_dustfree.py 36 48 66 74 80 86 92 97 146
echo "[chkdtmbatch] done $(date)"
