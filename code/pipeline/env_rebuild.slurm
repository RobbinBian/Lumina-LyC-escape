#!/bin/bash
#SBATCH --job-name=envreb
#SBATCH --output=/home/yuanbian/project/LyC/logs/envreb_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/envreb_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=180G
#SBATCH --time=12:00:00
# fig22 consumes per-snapshot environment caches it does not build itself, and
# the post-corrfix eviction removed them. Rebuild them, then fig22.
set -uo pipefail
export LD_LIBRARY_PATH="$HOME/.conda/envs/astro/lib:${LD_LIBRARY_PATH:-}"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$HOME/project/LyC/code/analysis"
echo "=== [miralda env] start $(date +%H:%M:%S) ==="
"$PY" plot_miralda_environment_density.py --force --workers 8 \
  --snaps 24 36 48 57 74 80 86 92 97 102 106 111 116 121 \
  && echo "=== [miralda env] OK $(date +%H:%M:%S) ===" || echo "=== [miralda env] FAILED $(date +%H:%M:%S) ==="
echo "=== [fig22] start $(date +%H:%M:%S) ==="
"$PY" plot_env_ratio_curves.py \
  && echo "=== [fig22] OK $(date +%H:%M:%S) ===" || echo "=== [fig22] FAILED $(date +%H:%M:%S) ==="
echo "=== done $(date) ==="
