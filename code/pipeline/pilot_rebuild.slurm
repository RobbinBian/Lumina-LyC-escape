#!/bin/bash
#SBATCH --job-name=pilot102
#SBATCH --output=/home/yuanbian/project/LyC/logs/pilot_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pilot_%j.err
#SBATCH --partition=mit_normal,ou_mki
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=16
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1460]
#SBATCH --mem-per-cpu=1500
#SBATCH --time=2:00:00
set -euo pipefail
cd "$HOME/project/LyC/code/pipeline"
echo "[pilot] start $(date +%s) $(date) on $(hostname)"
"$HOME/.conda/envs/astro/bin/python3" pipeline_halo.py \
    --snap 102 --dtm both --n-parallel 16 \
    --gid-file "$HOME/project/LyC/tables_rebuild/pilot_snap102.txt" \
    --tables-dir "$HOME/project/LyC/tables_rebuild" \
    --catalogs-dir /orcd/pool/008/yuanbian/LyC/catalogs_pilot
echo "[pilot] end $(date +%s) $(date)"
