#!/bin/bash
#SBATCH --job-name=appendfix
#SBATCH --output=/home/yuanbian/project/LyC/logs/appendfix_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/appendfix_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=96G
#SBATCH --time=8:00:00
# Append leftover partials into the catalogs. append_backfill_partials.py is
# dedup-safe (it excludes gids already present), so a snap whose partials were
# already merged is simply a no-op. snap080 is NOT included: its raw subfind
# tree (500cMpc_new_subfind_above_z_4p75) is gone from disk, so the script's
# get_halo_properties() call cannot run -- blocked pending Oliver.
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[appendfix] start $(date) on $(hostname)"
for SNAP in 126 116; do
  for VAR in dtm dustfree; do
    echo "=================== snap=$SNAP variant=$VAR ==================="
    "$PY" append_backfill_partials.py --snap "$SNAP" --variant "$VAR" || echo "[FAILED] snap=$SNAP variant=$VAR"
  done
done
echo "[appendfix] done $(date)"
