#!/bin/bash
#SBATCH --job-name=figs2
#SBATCH --output=/home/yuanbian/project/LyC/logs/figs2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/figs2_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# Phase-2 paper figure regeneration with snapshots extended to z=4.0
# (126/136). Run after recompute_mstars for 126/136 dtm has completed.
set -uo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
A="$HOME/project/LyC/code/analysis"
cd "$HOME/project/LyC"
declare -A status
run() {
    name=$1; shift
    echo "=== [$name] start $(date) ==="
    if "$PY" "$A/$name" "$@"; then status[$name]=OK; else status[$name]=FAILED; fi
    echo "=== [$name] ${status[$name]} $(date) ==="
}

run plot_global_emissivity_overview.py
run plot_reionization_consistency.py
run plot_global_absorption_channels.py
run plot_fig09c_fesc_distribution.py
run plot_fig5_fig6_catalog_style.py
run plot_property_escape_sweep_grid.py
run plot_property_density_atlas.py
run plot_muv_xiion_observational_axis.py
run plot_miralda_environment_density.py
run plot_fig14_dust_comparison_summary.py
run plot_band_resolved_escape.py
run plot_polar_escape_mu_statistics.py
run plot_sightline_bias.py

echo "=== copying regenerated figures into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
copy() { for f in "$@"; do [ -f "$SRC/$f" ] && cp -v "$SRC/$f" "$DST/$f"; done; }
copy fig01b_global_emissivity_overview_thesan_savgol_thesan_overlay_thesanbins_columns.pdf \
     fig01c_global_absorption_channels.pdf \
     fig09c_fesc_distribution.pdf \
     fig5_style_photon_density_catalog.pdf \
     fig06c_property_escape_sweep_grid_no074_102_106_111.pdf \
     fig08b_mstar_ndot_density_atlas.pdf \
     fig08c_mhalo_ndot_density_atlas.pdf \
     fig08d_sfr_ndot_density_atlas.pdf \
     fig_muv_xiion_observational_axis.pdf \
     fig14_dust_comparison_summary.pdf \
     fig07p_band_resolved_escape.pdf \
     fig18_polar_escape_mu_statistics.pdf \
     fig16_sightline_bias.pdf \
     fig15_reionization_consistency.pdf
[ -f "$SRC/fig_miralda_environment_fesc_mass.pdf" ] && \
    cp -v "$SRC/fig_miralda_environment_fesc_mass.pdf" \
          "$DST/fig_miralda_environment_fesc_mass_corrected_r10.pdf"

echo "=== summary ==="
for k in "${!status[@]}"; do echo "$k: ${status[$k]}"; done
