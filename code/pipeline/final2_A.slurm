#!/bin/bash
#SBATCH --job-name=fin2A
#SBATCH --output=/home/yuanbian/project/LyC/logs/fin2A_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fin2A_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
# Dependency-ordered: the two caches other figures read come first.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$*] start $(date) ==="; if $PY "$@"; then echo "=== [$1] OK $(date) ==="; else echo "=== [$1] FAILED $(date) ==="; fi; }
run plot_catalog_completeness_fused.py
run _build_qhii_volume_weighted.py
run plot_fig5_fig6_catalog_style.py
run plot_photon_density_fig5_style_allcatalog.py
run plot_mu_profile_shape_multiredshift.py
run plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins
run plot_global_emissivity_overview.py --smooth --overlay-thesan --thesan-mass-bins --halo-only
run plot_reionization_consistency.py
echo "=== group A done $(date) ==="
