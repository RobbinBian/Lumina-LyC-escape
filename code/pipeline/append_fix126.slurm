#!/bin/bash
#SBATCH --job-name=fix126
#SBATCH --output=/home/yuanbian/project/LyC/logs/fix126_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fix126_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=96G
#SBATCH --time=6:00:00
# Only snap126 dustfree: the audit proved dtm and 116 have nothing to append,
# so scanning them again is pure waste (the un-optimised scan burned 4.5h on
# 126 dtm alone before being killed).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[fix126] start $(date) on $(hostname)"
"$PY" append_backfill_partials.py --snap 126 --variant dustfree
echo "[fix126] done $(date)"
