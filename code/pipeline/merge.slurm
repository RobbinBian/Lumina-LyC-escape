#!/bin/bash
#SBATCH --job-name=merge
#SBATCH --output=/home/yuanbian/project/LyC/logs/merge_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/merge_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb  # ou_mki removed: preemptable, killed merge mid-run with SIGRTMIN+19
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
# Usage: sbatch --export=ALL,SNAP=86,DTM=both merge.slurm
set -euo pipefail
SNAP=${SNAP:?"set SNAP, e.g. --export=ALL,SNAP=86,DTM=both"}
DTM=${DTM:-both}
cd "$HOME/project/LyC"
echo "[merge] snap=$SNAP dtm=$DTM start $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" code/pipeline/pipeline_halo.py \
    --snap "$SNAP" --merge --dtm "$DTM"
echo "[merge] done $(date)"
