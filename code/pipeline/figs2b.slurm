#!/bin/bash
#SBATCH --job-name=figs2b
#SBATCH --output=/home/yuanbian/project/LyC/logs/figs2b_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/figs2b_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
# Fixup pass after the first phase-2 batch:
#  - overview cache force-rebuild (picks up corrected 126/136, drops 102/106)
#  - reionization consistency re-render from the new cache
#  - muv figure (BoxSize now read from catalog attrs)
#  - sightline (121 restored to SNAPS)
#  - BH-activity split extended to (92, 136)
#  - Table 1 body generation
set -uo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
A="$HOME/project/LyC/code/analysis"
cd "$HOME/project/LyC"
declare -A status
run() {
    name=$1; shift
    echo "=== [$name] start $(date) ==="
    if "$PY" "$A/$name" "$@"; then status[$name]=OK; else status[$name]=FAILED; fi
    echo "=== [$name] ${status[$name]} $(date) ==="
}

run plot_global_emissivity_overview.py --force
run plot_reionization_consistency.py
run plot_muv_xiion_observational_axis.py --force
run plot_sightline_bias.py
run plot_bh_activity_fesc_split.py
run make_table1.py

echo "=== copying into text/fig ==="
SRC="$HOME/project/LyC/figures/modern_astrophysics_series"
DST="$HOME/project/LyC/text/fig"
for f in fig01b_global_emissivity_overview_thesan_savgol_thesan_overlay_thesanbins_columns.pdf \
         fig15_reionization_consistency.pdf \
         fig_muv_xiion_observational_axis.pdf \
         fig16_sightline_bias.pdf \
         fig21_bh_activity_fesc_split.pdf; do
    [ -f "$SRC/$f" ] && cp -v "$SRC/$f" "$DST/$f"
done

echo "=== summary ==="
for k in "${!status[@]}"; do echo "$k: ${status[$k]}"; done
