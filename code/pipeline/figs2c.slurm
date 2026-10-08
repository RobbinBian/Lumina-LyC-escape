#!/bin/bash
#SBATCH --job-name=figs2c
#SBATCH --output=/home/yuanbian/project/LyC/logs/figs2c_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/figs2c_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
# Atlas rebuild: the stale per-snap caches only contained (36,57,80,121), so
# the z=4.0 column rendered blank. Back the caches up and rebuild fresh.
set -uo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
A="$HOME/project/LyC/code/analysis"
C="$HOME/project/LyC/figures/_intermediate_cache/modern_astrophysics_series"
cd "$HOME/project/LyC"
ts=$(date +%s)
for f in property_density_atlas_mhalo_v1.npz property_density_atlas_sfr_v1.npz; do
    [ -f "$C/$f" ] && mv -v "$C/$f" "$C/$f.bak$ts"
done
declare -A status
run() {
    name=$1; shift
    echo "=== [$name] start $(date) ==="
    if "$PY" "$A/$name" "$@"; then status[$name]=OK; else status[$name]=FAILED; fi
    echo "=== [$name] ${status[$name]} $(date) ==="
}
run plot_property_density_atlas.py
run plot_mstar_ndot_redshift_sequence.py

echo "=== copying into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
for f in fig08b_mstar_ndot_density_atlas.pdf fig08c_mhalo_ndot_density_atlas.pdf fig08d_sfr_ndot_density_atlas.pdf; do
    [ -f "$SRC/$f" ] && cp -v "$SRC/$f" "$DST/$f"
done
echo "=== summary ==="
for k in "${!status[@]}"; do echo "$k: ${status[$k]}"; done
