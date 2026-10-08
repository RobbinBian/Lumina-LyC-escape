#!/bin/bash
#SBATCH --job-name=all14B2
#SBATCH --output=/home/yuanbian/project/LyC/logs/all14B2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/all14B2_%j.err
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
IFS='|' read -ra JOBS <<< 'plot_global_absorption_channels.py --force|plot_budget_concentration.py|plot_fig09c_fesc_distribution.py|plot_fig14_dust_comparison_summary.py|plot_fig5_fig6_catalog_style.py|plot_mstar_halo_number_density.py|plot_mstar_mhalo_relation.py|plot_mstar_ndot_redshift_sequence.py|plot_photon_density_fig5_style_allcatalog.py|plot_polar_escape_mu_statistics.py|plot_sightline_bias.py|plot_muv_budget_truncation.py|plot_env_ratio_curves.py'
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
echo "=== group B done $(date) ==="
