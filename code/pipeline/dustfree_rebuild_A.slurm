#!/bin/bash
#SBATCH --job-name=dfA
#SBATCH --output=/home/yuanbian/project/LyC/logs/dfA_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/dfA_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=180G
#SBATCH --time=12:00:00
# Batch A of the dust-free migration: the global emissivity cache (which feeds
# tau / z_end via plot_reionization_consistency) plus the light per-halo
# distribution figures. Cache filenames all carry a _dustfree suffix so the old
# dtm caches cannot be silently reused.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/analysis"
echo "[dfA] start $(date) on $(hostname)"
for job in \
  "plot_global_emissivity_overview.py --force --smooth --overlay-thesan --thesan-mass-bins" \
  "plot_fig09c_fesc_distribution.py" \
  "plot_budget_concentration.py" \
  "plot_bh_activity_fesc_split.py" ; do
  echo "=================== $job"
  # shellcheck disable=SC2086
  "$PY" $job || echo "[FAILED] $job"
done
echo "[dfA] rerunning reionization consistency on the dust-free emissivity"
"$PY" plot_reionization_consistency.py || echo "[FAILED] reionization"
echo "[dfA] done $(date)"
