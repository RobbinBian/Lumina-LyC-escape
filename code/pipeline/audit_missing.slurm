#!/bin/bash
#SBATCH --job-name=audit
#SBATCH --output=/home/yuanbian/project/LyC/logs/audit_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/audit_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
# Usage: sbatch --export=ALL,SNAP=92 audit_missing.slurm
set -euo pipefail
SNAP=${SNAP:?"set SNAP"}
SAMPLE=${SAMPLE:-20000}
cd "$HOME/project/LyC/code/pipeline"
echo "[audit] snap=$SNAP sample=$SAMPLE start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" audit_missing_halos.py --snap "$SNAP" --sample "$SAMPLE"
echo "[audit] done $(date)"
