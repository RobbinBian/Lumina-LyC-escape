#!/bin/bash
#SBATCH --job-name=rb102106
#SBATCH --output=/home/yuanbian/project/LyC/logs/rb102106_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/rb102106_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=20:00:00
# Rebuild the paper figures whose SNAPS lists just gained 102 and 106.
# Both cleared _diag_vintage_crossing.py and _diag_gid_gaps.py on 2026-08-19.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
declare -A st
run() { n=$1; shift; echo "=== [$n] start $(date) ==="; if "$PY" "$n" "$@"; then st[$n]=OK; else st[$n]=FAILED; fi; echo "=== [$n] ${st[$n]} $(date) ==="; }

run plot_global_absorption_channels.py --force
run plot_mstar_ndot_redshift_sequence.py
run plot_mstar_mhalo_relation.py
run plot_fesc_mass_driver_diagnostics.py
run plot_fig09c_fesc_distribution.py
run plot_fig14_dust_comparison_summary.py
run plot_absorption_channels_by_mass.py --force
run plot_sightline_bias.py
run plot_bh_activity_fesc_split.py --force

echo "=== copying into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
for f in fig01c_global_absorption_channels.pdf \
         fig08b_mstar_ndot_density_atlas.pdf \
         fig08c_mstar_mhalo_relation_facets.pdf \
         fig08c_mhalo_ndot_density_atlas.pdf \
         fig09b_fesc_estimator_residuals.pdf \
         fig09c_fesc_distribution.pdf \
         fig14_dust_comparison_summary.pdf \
         fig14b_dust_channel_share_by_mass.pdf \
         fig16_sightline_bias.pdf \
         fig21c_bh_activity_fesc_massgrid.pdf \
         fig21f_bh_activity_fesc_violin_massgrid.pdf ; do
    [ -f "$SRC/$f" ] && cp -v "$SRC/$f" "$DST/$f"
done

echo "=== summary ==="
for k in "${!st[@]}"; do echo "$k: ${st[$k]}"; done
