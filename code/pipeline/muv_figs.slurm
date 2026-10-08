#!/bin/bash
#SBATCH --job-name=muvfig
#SBATCH --output=/home/yuanbian/project/LyC/logs/muvfig_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/muvfig_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=12:00:00
# muv_*.hdf5 now lives under catalogs_newgc, so rebuild the two figures that
# read it. The data is bit-identical to before, this is about provenance.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
run() { echo "=== [$1] start $(date +%H:%M:%S) ==="; if $PY "$@"; then echo "=== [$1] OK ==="; else echo "=== [$1] FAILED ==="; fi; }
run _diag_muv_ion_join.py
run plot_muv_xiion_observational_axis.py --force
run plot_muv_budget_truncation.py
echo "=== done $(date) ==="
