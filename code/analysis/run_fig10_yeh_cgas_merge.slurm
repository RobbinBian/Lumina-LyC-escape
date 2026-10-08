#!/bin/bash
#SBATCH --job-name=fig10_cgas_merge
#SBATCH --output=/home/yuanbian/project/LyC/logs/fig10_cgas_merge_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/fig10_cgas_merge_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail

PYTHON="${PYTHON:-$HOME/.conda/envs/astro/bin/python3}"
PROJECT="/home/yuanbian/project/LyC"

export PYTHONUNBUFFERED=1
cd "$PROJECT"

"$PYTHON" - <<'PYEOF'
import importlib.util
import sys
from pathlib import Path

path = Path("code/analysis/plot_fesc_mass_driver_diagnostics.py")
spec = importlib.util.spec_from_file_location("plot_fesc_mass_driver_diagnostics", path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

mod.update_yeh_driver_cache_with_clumping(force=False)
mod.plot_fesc_mstar_yeh_driver_delta(force=False)
PYEOF
