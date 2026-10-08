#!/bin/bash
#SBATCH --job-name=all14A2
#SBATCH --output=/home/yuanbian/project/LyC/logs/all14A2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/all14A2_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
# All paper figures rebuilt on the full 14-snapshot set (024-121), with
# 126/136 removed as the imposed-UVB continuation branch.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
IFS='|' read -ra JOBS <<< 'plot_fesc_mass_driver_diagnostics.py|plot_bh_activity_fesc_split.py --force|plot_absorption_channels_by_mass.py --force|plot_property_escape_sweep_grid.py|plot_band_resolved_escape.py'
for j in "${JOBS[@]}"; do
  echo "=== [$j] start $(date) ==="
  # shellcheck disable=SC2086
  if $PY $j; then echo "=== [$j] OK $(date) ==="; else echo "=== [$j] FAILED $(date) ==="; fi
done
echo "=== copying refreshed figures into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
for d in "$DST"/*.pdf; do
  b=$(basename "$d")
  [ -f "$SRC/$b" ] && [ "$SRC/$b" -nt "$d" ] && cp -v "$SRC/$b" "$d"
done
echo "=== group A done $(date) ==="
