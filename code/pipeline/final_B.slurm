#!/bin/bash
#SBATCH --job-name=finalB
#SBATCH --output=/home/yuanbian/project/LyC/logs/finalB_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/finalB_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$*] start $(date) ==="; if $PY "$@"; then echo "=== [$1] OK $(date) ==="; else echo "=== [$1] FAILED $(date) ==="; fi; }
run plot_global_absorption_channels.py --force
run plot_budget_concentration.py
run plot_fig09c_fesc_distribution.py
run plot_fig14_dust_comparison_summary.py
run plot_fig5_fig6_catalog_style.py
run plot_mstar_halo_number_density.py
run plot_mstar_mhalo_relation.py
run plot_mstar_ndot_redshift_sequence.py
run plot_photon_density_fig5_style_allcatalog.py
run plot_polar_escape_mu_statistics.py
run plot_sightline_bias.py
run plot_mu_profile_shape_multiredshift.py
run plot_muv_xiion_observational_axis.py
run plot_muv_budget_truncation.py
run plot_env_ratio_curves.py
# fig01b needs its flags; a bare run builds the 5-bin figure the paper omits.
run plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins
run plot_global_emissivity_overview.py --smooth --overlay-thesan --thesan-mass-bins --halo-only
run plot_reionization_consistency.py
echo "=== group B done $(date) ==="
