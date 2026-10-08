#!/bin/bash
# Rebuild the flat simulation view that config.SIMPATH_Z_{HIGH,LOW} point at.
#
# Upstream splits the official Lumina data into snapshots/ and group_files/,
# while the pipeline expects both in one directory.  This creates that flat view
# out of symlinks we own, instead of depending on the Flagship_new/output links
# maintained elsewhere -- those changed under us twice, once substituting a
# different FOF+SUBFIND run and once leaving every snap 080 link dangling.
#
# Safe to re-run; symlinks are replaced in place.  Run it whenever upstream adds
# new snapshots or group files.
set -euo pipefail

ROOT=/home/yuanbian/project/LyC/simtree
OFFICIAL=/orcd/data/mvogelsb/005/Lumina

link_tree() {
    local name="$1" tree="$2"
    local dest="${ROOT}/${name}"
    mkdir -p "${dest}"
    local n=0
    for sub in snapshots group_files; do
        if [[ ! -d "${tree}/${sub}" ]]; then
            echo "  WARNING: ${tree}/${sub} missing"
            continue
        fi
        for f in "${tree}/${sub}"/*; do
            [[ -e "$f" ]] || continue
            ln -sfn "$f" "${dest}/$(basename "$f")"
            n=$((n + 1))
        done
    done
    # Drop links whose target has gone away, so a stale entry can never shadow
    # a real file or be silently read as empty.
    local dead=0
    for l in "${dest}"/*; do
        if [[ -L "$l" && ! -e "$l" ]]; then
            echo "  removing dead link: $(basename "$l") -> $(readlink "$l")"
            rm -f "$l"
            dead=$((dead + 1))
        fi
    done
    echo "  ${name}: ${n} links, ${dead} dead removed -> ${dest}"
}

echo "refreshing flat sim view under ${ROOT}"
link_tree above "${OFFICIAL}/Lumina_above_z_4p75"
link_tree below "${OFFICIAL}/Lumina_below_z_4p75"

echo
echo "verifying a sample of snapshots resolve:"
"$HOME/.conda/envs/astro/bin/python" - <<'PY'
import os, sys
sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import config
bad = []
for snap in (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121, 126, 131, 136):
    sp = config.get_simpath(snap)
    ok_snap = os.path.exists(os.path.join(sp, f"snap_{snap:03d}.hdf5"))
    ok_gc = os.path.exists(os.path.join(sp, f"fof_subhalo_tab_{snap:03d}.hdf5"))
    if not (ok_snap and ok_gc):
        bad.append((snap, ok_snap, ok_gc))
    print(f"  {snap:>4}  snap={ok_snap}  groupcat={ok_gc}")
if bad:
    print("\nMISSING:", bad)
    raise SystemExit(1)
print("\nall resolved")
PY
