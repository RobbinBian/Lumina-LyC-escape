#!/bin/bash
#SBATCH --job-name=starfix
#SBATCH --output=/home/yuanbian/project/LyC/logs/starfix_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/starfix_%j.err
#SBATCH --partition=mit_normal,sched_mit_mvogelsb
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --constraint=rocky8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -uo pipefail
cd "$HOME/project/LyC/code/pipeline"
PY="$HOME/.conda/envs/astro/bin/python3"

BAD="080 086 097 102 106 116 121"
GOOD="024 036 048 057 074 092 111"

# PHASE 1 (check-all) already run in job 21049466: the seven healthy
# snapshots returned 100.000% label==owner with 0 rows to change, which is
# the positive control for the fingerprint method. Not repeated here.

echo "######## PHASE 2: apply to the seven corrupted snapshots"
rc_total=0
for s in $BAD; do
  "$PY" repair_stars_gid.py --snap $((10#$s)) --variant both --apply
  rc=$?
  rc_total=$((rc_total|rc))
  echo "[phase2] snap$s apply rc=$rc"
done

echo "######## PHASE 3: re-check the seven (expect ~100% agreement now)"
for s in $BAD; do
  "$PY" repair_stars_gid.py --snap $((10#$s)) --variant both --check || echo "[phase3] snap$s recheck rc=$?"
done

echo "######## PHASE 4: physical sanity, r(log M_stars, log n_star) per snapshot"
"$PY" - <<'PYEOF'
import hdf5plugin, h5py, numpy as np
for s in (24,36,48,57,74,80,86,92,97,102,106,111,116,121):
    p=f"/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{s:03d}_dustfree.hdf5"
    try:
        with h5py.File(p,"r") as f:
            h=float(f.attrs["HubbleParam"]); mu=1e10/h
            n=min(400_000, f["gid"].shape[0])
            gid=np.asarray(f["gid"][:n],np.int64)
            ms=np.asarray(f["M_stars"][:n],float)*mu
            sg=np.asarray(f["stars/gid"][:],np.int64)
            off=np.asarray(f["stars/offset"][:],np.int64)
        nall=off[1:]-off[:-1]
        o=np.argsort(sg,kind="stable"); sgs=sg[o]
        loc=np.searchsorted(sgs,gid); ok=loc<sgs.size
        ok[ok]&=sgs[loc[ok]]==gid[ok]
        rows=o[loc[ok]]; nst=nall[rows]; m=ms[ok]
        g=(m>0)&(nst>0)
        r=np.corrcoef(np.log10(m[g]),np.log10(nst[g]))[0,1]
        sel=(m>1e9)&(nst>0)
        med=float(np.median(nst[sel])) if sel.any() else float("nan")
        print(f"snap{s:03d}  r={r:+.4f}  median n_star(M*>1e9)={med:.0f}  {'OK' if r>0.9 else 'STILL BAD'}")
    except Exception as e:
        print(f"snap{s:03d}  ERR {e}")
PYEOF
echo "######## done, total apply rc=$rc_total"
exit $rc_total
