#!/bin/bash
#SBATCH --job-name=scalaraud
#SBATCH --output=/home/yuanbian/project/LyC/logs/scalaraud_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/scalaraud_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
# The fig5/fig6 completeness NUMERATOR comes from
# figures/catalog_audit_full/science/scalar_{snap}_dtm.npz, all dated 2026-06-25,
# i.e. before every snapshot's promotion, with snap 086 missing entirely.
# Regenerate the science stage only, against catalogs_newgc, for all 14.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
echo "=== [scalar audit] start $(date) ==="
"$PY" explore_lumina_catalog_full.py --stages science --force \
    --variants dtm \
    --snaps 24 36 48 57 74 80 86 92 97 102 106 111 116 121 \
  && echo "=== [scalar audit] OK $(date) ===" || echo "=== [scalar audit] FAILED $(date) ==="

echo "=== [completeness denominator] start $(date) ==="
"$PY" plot_catalog_completeness_fused.py \
  && echo "=== [completeness] OK $(date) ===" || echo "=== [completeness] FAILED $(date) ==="

echo "=== [fig5/fig6] start $(date) ==="
"$PY" plot_fig5_fig6_catalog_style.py \
  && echo "=== [fig5/fig6] OK $(date) ===" || echo "=== [fig5/fig6] FAILED $(date) ==="
echo "=== done $(date) ==="
