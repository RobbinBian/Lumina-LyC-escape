#!/bin/bash
#SBATCH --job-name=fig01b14
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig01b14_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig01b14_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=24:00:00
# fig01b with PLOT_SNAP_MIN=24, i.e. all 14 usable snapshots. The flags matter:
# the paper's figure is the --thesan-mass-bins (4-bin) variant, and the
# --halo-only run is what text/fig/fig01b_global_emissivity_overview_haloonly.pdf
# is copied from, under a different name. A bare invocation builds the 5-bin
# "columns" figure the paper does not use.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"

echo "=== [columns] start $(date) ==="
"$PY" plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins \
  && echo "=== [columns] OK $(date) ===" || echo "=== [columns] FAILED $(date) ==="

echo "=== [halo-only] start $(date) ==="
"$PY" plot_global_emissivity_overview.py --smooth --overlay-thesan --thesan-mass-bins --halo-only \
  && echo "=== [halo-only] OK $(date) ===" || echo "=== [halo-only] FAILED $(date) ==="

echo "=== [fig15 on the new cache] start $(date) ==="
"$PY" plot_reionization_consistency.py \
  && echo "=== [fig15] OK $(date) ===" || echo "=== [fig15] FAILED $(date) ==="

SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
# The halo-only output carries the exclusion set in its name; main.tex wants
# the bare name, so this copy renames.
HO="$SRC/fig01b_global_emissivity_overview_thesan_savgol_thesan_overlay_thesanbins_haloonly_no126_136.pdf"
[ -f "$HO" ] && cp -v "$HO" "$DST/fig01b_global_emissivity_overview_haloonly.pdf"
[ -f "$SRC/fig15_reionization_consistency.pdf" ] && cp -v "$SRC/fig15_reionization_consistency.pdf" "$DST/"
echo "=== done $(date) ==="
