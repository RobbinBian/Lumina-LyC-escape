#!/bin/bash
#SBATCH --job-name=fig09b
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig09b_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig09b_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=8:00:00
# Retry after fixing the hardcoded 2-column grid that crashed
# plot_fesc_mass_ridges and blocked fig09b. The trend cache (v4, with 102/106)
# was already written by job 20779475 before the crash, so this should not
# re-read the catalogs.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
cd "$HOME/project/LyC/code/analysis"
echo "=== fig09b retry start $(date) ==="
"$HOME/.conda/envs/astro/bin/python" plot_fesc_mass_driver_diagnostics.py; rc=$?
echo "=== rc=$rc $(date) ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
[ -f "$SRC/fig09b_fesc_estimator_residuals.pdf" ] && cp -v "$SRC/fig09b_fesc_estimator_residuals.pdf" "$DST/"
