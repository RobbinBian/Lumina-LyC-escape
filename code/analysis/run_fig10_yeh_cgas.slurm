#!/bin/bash
#SBATCH --job-name=fig10_cgas
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig10_cgas_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig10_cgas_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-7

set -euo pipefail

PYTHON="${PYTHON:-$HOME/.conda/envs/astro/bin/python3}"
PROJECT="/home/yuanbian/project/LyC"
SNAPS=(36 48 57 74 80 92 97 121)
SNAP="${SNAPS[$SLURM_ARRAY_TASK_ID]}"

export PYTHONUNBUFFERED=1
cd "$PROJECT"

"$PYTHON" - <<PYEOF
import importlib.util
import sys
from pathlib import Path

path = Path("code/analysis/plot_fesc_mass_driver_diagnostics.py")
spec = importlib.util.spec_from_file_location("plot_fesc_mass_driver_diagnostics", path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

mod.load_or_build_yeh_clump_snap_accumulators(${SNAP}, force=False)
PYEOF
