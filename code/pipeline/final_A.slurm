#!/bin/bash
#SBATCH --job-name=finalA
#SBATCH --output=/home/yuanbian/project/LyC/logs/finalA_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/finalA_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
# Final rebuild, group A (catalogue-scanning). Everything now reads
# catalogs_newgc/ and tables_newgc/; muv_*.hdf5 alone stays under catalogs/
# because it was never duplicated, and its gid join is verified.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$*] start $(date) ==="; if $PY "$@"; then echo "=== [$1] OK $(date) ==="; else echo "=== [$1] FAILED $(date) ==="; fi; }
run plot_fesc_mass_driver_diagnostics.py
run plot_bh_activity_fesc_split.py --force
run plot_absorption_channels_by_mass.py --force
run plot_property_escape_sweep_grid.py
run plot_band_resolved_escape.py
echo "=== group A done $(date) ==="
