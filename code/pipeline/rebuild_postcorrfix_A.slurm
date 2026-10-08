#!/bin/bash
#SBATCH --job-name=pcA
#SBATCH --output=/home/yuanbian/project/LyC/logs/pcA_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pcA_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=36:00:00
# Full rebuild after the corrfix batch (last snapshot 2026-08-19 19:07:25).
# Every cache older than that was evicted to *.precorrfix_bak.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$*] start $(date +%H:%M:%S) ==="; if $PY "$@"; then echo "=== [$1] OK $(date +%H:%M:%S) ==="; else echo "=== [$1] FAILED $(date +%H:%M:%S) ==="; fi; }
run plot_fesc_mass_driver_diagnostics.py
run plot_bh_activity_fesc_split.py --force
run plot_absorption_channels_by_mass.py --force
run plot_property_escape_sweep_grid.py
run plot_band_resolved_escape.py
run plot_fig14_dust_comparison_summary.py
echo "=== group A done $(date) ==="
