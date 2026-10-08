#!/bin/bash
#SBATCH --job-name=fig6sfr
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig6_add_sfr_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig6_add_sfr_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# 2026-08-07: adds a 4th (SFR) row to fig6_style_photon_percentiles_catalog.pdf
# and drops the intrinsic-weighted curves (Aaron feedback on fig19: swap the
# number-based "brightest fraction" concentration metric for direct physical
# benchmarks -- median/16-84% Mhalo, Mstars, SFR of the escaped-budget
# population). SFR_200 is a new required key across all CACHE_SNAPS, so
# build_cache() re-reads every catalog; everything else (mhalo/mstar/ndot
# quantiles + full histograms) is already cached and reused as-is.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC"
echo "[fig6-add-sfr] start $(date) on $(hostname)"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, "code/analysis")
import plot_fig5_fig6_catalog_style as m

m.setup_style()
stats = m.load_cache(force=False)
out = m.plot_fig6(stats)
m.copy_to_text_fig([out])
print("[fig6-add-sfr] done", flush=True)
EOF
echo "[fig6-add-sfr] finished $(date)"
