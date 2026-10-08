#!/bin/bash
set -euo pipefail
cd /orcd/home/002/yuanbian/project/LyC/figures/agn_mode_exploration
phase_python=/home/yuanbian/.conda/envs/astro/bin/python3
"$phase_python" phase_2r200.py prepare
phase_scan=$(sbatch --parsable --job-name=phase2r_scan --array=0-127%8 phase_2r200.slurm scan)
phase_scan=${phase_scan%%;*}
phase_los=$(sbatch --parsable --job-name=phase2r_los --array=0-63%4 --dependency="afterok:${phase_scan}" phase_2r200.slurm trace)
phase_los=${phase_los%%;*}
phase_render=$(sbatch --parsable --job-name=phase2r_render --cpus-per-task=2 --mem=16G --time=01:00:00 --dependency="afterok:${phase_los}" phase_2r200.slurm render)
phase_render=${phase_render%%;*}
"$phase_python" - "$phase_scan" "$phase_los" "$phase_render" <<'PY'
import datetime,json,sys
from pathlib import Path
p=Path('data/phase_2r200_snap121/jobs.json')
p.write_text(json.dumps(dict(submitted=datetime.datetime.now().isoformat(),scan=sys.argv[1],los=sys.argv[2],render=sys.argv[3]),indent=2)+'\n')
print(p.read_text())
PY
