#!/bin/bash
#SBATCH --job-name=rlnewgc
#SBATCH --output=/home/yuanbian/project/LyC/logs/rlnewgc_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/rlnewgc_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=24:00:00
# Re-run the two figures that read runlists, now sourced from tables_newgc/ so
# the gids match the group catalogue the catalogs were merged against. The
# completeness caches were bumped to v2 because their numerators are built from
# those gids.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"

for j in "plot_fig5_fig6_catalog_style.py" ; do
  echo "=== [$j] start $(date) ==="
  if $PY $j; then echo "=== [$j] OK $(date) ==="; else echo "=== [$j] FAILED $(date) ==="; fi
done

echo "=== [fig01b columns] start $(date) ==="
"$PY" plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins \
  && echo "=== [fig01b columns] OK $(date) ===" || echo "=== [fig01b columns] FAILED $(date) ==="
echo "=== [fig01b halo-only] start $(date) ==="
"$PY" plot_global_emissivity_overview.py --smooth --overlay-thesan --thesan-mass-bins --halo-only \
  && echo "=== [fig01b halo-only] OK $(date) ===" || echo "=== [fig01b halo-only] FAILED $(date) ==="
echo "=== [fig15] start $(date) ==="
"$PY" plot_reionization_consistency.py \
  && echo "=== [fig15] OK $(date) ===" || echo "=== [fig15] FAILED $(date) ==="

SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
HO="$SRC/fig01b_global_emissivity_overview_thesan_savgol_thesan_overlay_thesanbins_haloonly_no126_136.pdf"
[ -f "$HO" ] && cp -v "$HO" "$DST/fig01b_global_emissivity_overview_haloonly.pdf"
for b in fig15_reionization_consistency.pdf fig5_style_photon_density_catalog.pdf fig6_style_photon_percentiles_catalog.pdf; do
  for d in "$SRC" "$HOME/project/LyC/figures/multi_z"; do
    [ -f "$d/$b" ] && [ "$d/$b" -nt "$DST/$b" ] && cp -v "$d/$b" "$DST/$b"
  done
done
echo "=== done $(date) ==="
