#!/bin/bash
#SBATCH --job-name=verifysnaps
#SBATCH --output=/home/yuanbian/project/LyC/logs/verifysnaps_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/verifysnaps_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=48G
#SBATCH --time=6:00:00
# For each snap: compare merged dtm catalog halo count against the raw
# group catalog's count of subhalos with >=1 star particle (a much more
# meaningful denominator than runlist_total, which counts ALL FOF candidates
# regardless of whether they ever formed stars -- confirmed misleading for
# snap024/057 on 2026-07-24). Skips 48/80: their raw group-catalog path
# (500cMpc_new_subfind_above_z_4p75) no longer exists on disk (known issue,
# needs Oliver).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[verify] start $(date) on $(hostname)"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
import h5py
import numpy as np
from config import get_simpath

CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs"
SNAPS = (36, 48, 66, 74, 80, 86, 92, 97, 146)

for snap in SNAPS:
    tag = f"snap{snap:03d}"
    try:
        cat_path = f"{CATALOG_DIR}/ion_{snap:03d}_dtm.hdf5"
        with h5py.File(cat_path, "r") as f:
            n_merged = int(f["Ndot_int"].shape[0])
    except Exception as exc:
        print(f"{tag}: catalog read failed: {exc}", flush=True)
        continue

    simpath = get_simpath(snap)
    fof_path = f"{simpath}/fof_subhalo_tab_{snap:03d}.hdf5"
    try:
        with h5py.File(fof_path, "r") as f:
            lens = f["Subhalo"]["SubhaloLenType"][:, 4]
            n_total_sub = lens.shape[0]
            n_with_stars = int((lens >= 1).sum())
    except (FileNotFoundError, OSError) as exc:
        print(f"{tag}: merged={n_merged:,}  raw group catalog UNREADABLE ({fof_path}): {exc}", flush=True)
        continue

    ratio = n_merged / n_with_stars if n_with_stars else float("nan")
    verdict = "essentially complete" if 0.8 <= ratio <= 1.3 else ("SHORTFALL" if ratio < 0.8 else "exceeds naive proxy (fine)")
    print(
        f"{tag}: merged={n_merged:,}  raw_total_subhalos={n_total_sub:,}  "
        f"raw_with_stars={n_with_stars:,}  merged/with_stars={ratio:.3f}  [{verdict}]",
        flush=True,
    )
EOF
echo "[verify] done $(date)"
