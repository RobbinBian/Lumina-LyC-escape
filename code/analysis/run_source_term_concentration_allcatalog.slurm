#!/bin/bash
#SBATCH --job-name=src_term_allcat
#SBATCH --output=/home/yuanbian/project/LyC/logs/source_term_concentration_allcatalog_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/source_term_concentration_allcatalog_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --export=ALL

set -euo pipefail

PROJECT="/home/yuanbian/project/LyC"
PYTHON="${PYTHON:-/home/software/anaconda3/2023.07/bin/python}"

export PYTHONUNBUFFERED=1
export HDF5_USE_FILE_LOCKING=FALSE

cd "$PROJECT"

echo "[INFO] source-term concentration all-catalog job"
echo "[INFO] host=$(hostname)"
echo "[INFO] python=$PYTHON"
date

"$PYTHON" code/analysis/plot_source_term_concentration.py \
  --snaps 24 36 48 57 74 80 92 97 102 106 111 116 121 126 131 \
  --xaxes mass \
  --skip-partial-age

date
echo "[INFO] finished"
