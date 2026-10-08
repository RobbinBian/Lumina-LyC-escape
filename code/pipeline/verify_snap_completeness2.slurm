#!/bin/bash
#SBATCH --job-name=verifysnaps2
#SBATCH --output=/home/yuanbian/project/LyC/logs/verifysnaps2_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/verifysnaps2_%j.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --constraint=rocky8
#SBATCH --exclude=node[1431-1447]
#SBATCH --mem=48G
#SBATCH --time=6:00:00
# Same check as verify_snap_completeness.slurm, for the remaining
# 102/106/131/141/152/155/158, PLUS a corrected re-check of 024 (memory:
# 24/141/152/155 need the patched simpath override -- fof_subhalo_tab_024 at
# the unpatched get_simpath() location may be a stale/misaligned subfind
# rerun, which would make the earlier unpatched star-count check unreliable).
set -euo pipefail
PY="$HOME/.conda/envs/astro/bin/python3"
cd "$HOME/project/LyC/code/pipeline"
echo "[verify2] start $(date) on $(hostname)"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
import h5py
from config import get_simpath

CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs"
SIMPATH_OVERRIDE = {
    24: "/orcd/pool/008/yuanbian/LyC/snap024_patch",
    141: "/orcd/pool/008/yuanbian/LyC/snap141_patch",
    152: "/orcd/pool/008/yuanbian/LyC/snap152_patch",
    155: "/orcd/pool/008/yuanbian/LyC/snap155_patch",
}
SNAPS = (24, 102, 106, 131, 141, 152, 155, 158)

for snap in SNAPS:
    tag = f"snap{snap:03d}"
    try:
        cat_path = f"{CATALOG_DIR}/ion_{snap:03d}_dtm.hdf5"
        with h5py.File(cat_path, "r") as f:
            n_merged = int(f["Ndot_int"].shape[0])
    except Exception as exc:
        print(f"{tag}: catalog read failed: {exc}", flush=True)
        continue

    simpath = SIMPATH_OVERRIDE.get(snap, get_simpath(snap))
    used_patch = snap in SIMPATH_OVERRIDE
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
        f"{tag} [{'patched' if used_patch else 'default'} simpath]: merged={n_merged:,}  "
        f"raw_total_subhalos={n_total_sub:,}  raw_with_stars={n_with_stars:,}  "
        f"merged/with_stars={ratio:.3f}  [{verdict}]",
        flush=True,
    )
EOF
echo "[verify2] done $(date)"
