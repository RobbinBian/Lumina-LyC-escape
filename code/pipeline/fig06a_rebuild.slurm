#!/bin/bash
#SBATCH --job-name=fig06a
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig06a_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig06a_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
# Rebuild the prelim-science caches over all paired dtm+dustfree snapshots
# (now including 126/136) and re-render the reworked two-panel fig06a.
# Submit with: sbatch --dependency=afterok:<126-dustfree-merge-job> fig06a_rebuild.slurm
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC"
echo "[fig06a] cache rebuild start $(date) on $(hostname)"
"$PY" code/analysis/plot_preliminary_science_figures.py \
    --rebuild-scalar --rebuild-star --skip-env
echo "[fig06a] rendering reworked fig06a $(date)"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, "code/analysis")
import plot_modern_astrophysics_series as m
m.setup_style()
m.plot_halo_stellar_nested_panels()
EOF
cp -v figures/modern_astrophysics_series/fig06a_redshift_halo_stellar_stack.pdf text/fig/
echo "[fig06a] done $(date)"
