#!/bin/bash
#SBATCH --job-name=all14C2
#SBATCH --output=/home/yuanbian/project/LyC/logs/all14C2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/all14C2_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=24:00:00
# Group C: the two figures whose snapshot range was set by a bound rather than
# a list. plot_global_emissivity_overview now starts at snap 024, which also
# feeds plot_reionization_consistency (fig15), so fig15 is re-run after it and
# its z_mid/tau must be re-checked against main.tex.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
for j in plot_global_emissivity_overview.py plot_mu_profile_shape_multiredshift.py plot_reionization_consistency.py; do
  echo "=== [$j] start $(date) ==="
  if "$PY" "$j"; then echo "=== [$j] OK $(date) ==="; else echo "=== [$j] FAILED $(date) ==="; fi
done
echo "=== copying refreshed figures into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
for d in "$DST"/*.pdf; do
  b=$(basename "$d")
  [ -f "$SRC/$b" ] && [ "$SRC/$b" -nt "$d" ] && cp -v "$SRC/$b" "$d"
done
echo "=== group C done $(date) ==="
