#!/bin/bash
#SBATCH --job-name=corr066
#SBATCH --output=/orcd/pool/008/yuanbian/LyC/logs/corr066_%j.out
#SBATCH --error=/orcd/pool/008/yuanbian/LyC/logs/corr066_%j.out
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=8:00:00
#SBATCH --partition=sched_mit_mvogelsb

# snap066's merge wrote the main table and stars/ but no correction layer, so
# Ndot_outside and every *_corr column are absent. The paper's photon budget
# is defined on Ndot_esc_corr, so without this the snapshot either cannot be
# plotted or, worse, would be plotted on a different definition than the rest.
# Dirs are passed explicitly: correct_outside_stars.slurm defaults elsewhere.
set -euo pipefail
echo "[corr066] start $(date -Is) on $(hostname)"
~/.conda/envs/astro/bin/python \
    /home/yuanbian/project/LyC/code/pipeline/correct_outside_stars.py \
    --snap 66 --dtm both \
    --catalogs-dir /home/yuanbian/orcd/pool/LyC/catalogs_newgc \
    --tables-dir /home/yuanbian/project/LyC/tables_newgc
echo "[corr066] done $(date -Is)"
