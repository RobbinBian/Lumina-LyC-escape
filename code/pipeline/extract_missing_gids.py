"""Stream-read done-log per snap; mark gids; save missing per-snap as soon as ready."""
import sys, glob, numpy as np, os, time
from concurrent.futures import ProcessPoolExecutor

DLOG="/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"
RL_DIR="/home/yuanbian/project/LyC/tables"

def process_snap(snap):
    t0=time.time()
    sp=f"{snap:03d}"
    rl=np.load(f"{RL_DIR}/runlist_snap{sp}.npy")
    rlset=set(int(x) for x in rl.tolist())
    seen=set()
    n_lines=0
    for f in glob.glob(f"{DLOG}/done_snap{sp}_*.tsv"):
        try:
            with open(f) as fh:
                next(fh, None)
                for ln in fh:
                    n_lines+=1
                    i=ln.find('\t')
                    if i<0: continue
                    try: seen.add(int(ln[:i]))
                    except: pass
        except Exception as e:
            print(f"snap{sp} ERR {f}: {e}", flush=True)
    missing=sorted(g for g in rlset if g not in seen)
    out=f"{RL_DIR}/snap{sp}_refill_gids.txt"
    np.savetxt(out, np.array(missing,dtype=np.int64), fmt="%d")
    print(f"snap{sp}: total={len(rlset):,} done_in_rl={len(seen & rlset):,} missing={len(missing):,} lines={n_lines:,} {time.time()-t0:.0f}s -> {out}", flush=True)
    return (sp, len(missing))

snaps=[74,97,102,106,111]
print(f"START processing {len(snaps)} snaps in parallel at {time.strftime('%H:%M:%S')}", flush=True)
with ProcessPoolExecutor(max_workers=5) as ex:
    list(ex.map(process_snap, snaps))
print("ALL DONE", flush=True)
