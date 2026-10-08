#!/bin/bash
#SBATCH --job-name=fig6hmap
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig6_heatmap_cache_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig6_heatmap_cache_%j.err
#SBATCH --partition=sched_mit_mvogelsb,mit_normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Extends the fig5/fig6 catalog-style cache (fig5_fig6_catalog_style_v6*.npz)
# with the full (un-collapsed) intrinsic/escaped weighted histograms of
# mhalo/mstar/ndot for the 9 FIG6_SNAPS -- previously only their 16/50/84
# quantile summary was persisted. These histograms back the heatmap
# background of the merged fig06a + fig6_style figure (2026-08-07 request:
# fig06a_budget_handover_map.pdf and fig6_style_photon_percentiles_catalog.pdf
# combined into one, heatmap behind the fig6-style median/16-84% lines).
#
# The per-snap incremental cache design (build_cache() in
# plot_fig5_fig6_catalog_style.py) reuses everything already cached (z,
# volume, quantiles, fig5-only snaps) and only re-reads the catalog HDF5 for
# the 9 snaps missing the new *_hist_int/*_hist_esc keys, checkpointing after
# each snap so a re-submit resumes rather than restarting.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC"
echo "[fig6-heatmap-cache] start $(date) on $(hostname)"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, "code/analysis")
import plot_fig5_fig6_catalog_style as m

m.setup_style()
print(f"[fig6-heatmap-cache] FULL_HIST_SNAPS = {sorted(m.FULL_HIST_SNAPS)}", flush=True)
stats = m.load_cache(force=False)
missing = [
    f"snap{snap:03d}_{name}_hist_int"
    for snap in m.FULL_HIST_SNAPS
    for name in ("mhalo", "mstar", "ndot")
    if f"snap{snap:03d}_{name}_hist_int" not in stats
]
if missing:
    raise RuntimeError(f"cache rebuild incomplete, still missing: {missing}")
print("[fig6-heatmap-cache] all required histogram keys present", flush=True)
EOF
echo "[fig6-heatmap-cache] done $(date)"
