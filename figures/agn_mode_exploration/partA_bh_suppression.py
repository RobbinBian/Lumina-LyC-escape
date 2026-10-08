#!/usr/bin/env python3
"""Part A: does the pressure criterion sculpt the lambda axis near the break?

Per-BH suppression factor S = BH_Mdot / BH_MdotBondi at snap 116 (z=5.0),
for dominant BHs of intermediate-band halos, as a function of measured
lambda. Also: any radio-mode history (BH_CumEgyInjection_RM > 0)?
"""
import time
import h5py
import numpy as np

t0 = time.time()
SNAP = "/home/yuanbian/project/LyC/simtree/above/snap_116.hdf5"
FOF = "/home/yuanbian/project/LyC/simtree/above/fof_subhalo_tab_116.hdf5"
NG_READ = 20_000_000
OUT = "bh_p5_band_snap116.npz"


def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)


with h5py.File(SNAP, "r") as f:
    p5 = {}
    for k in ("BH_Mass", "BH_Mdot", "BH_MdotBondi", "BH_MdotEddington",
              "BH_Pressure", "BH_CumEgyInjection_QM", "BH_CumEgyInjection_RM"):
        p5[k] = f["PartType5"][k][:]
        log(f"read PartType5/{k}")
nbh = p5["BH_Mass"].size
log(f"BHs total: {nbh}")

with h5py.File(FOF, "r") as g:
    h = float(g["Parameters"].attrs["HubbleParam"])
    ng = int(g["Header"].attrs["Ngroups_Total"])
    n = min(NG_READ, ng)
    lent = g["Group/GroupLenType"][:n]
    log("read GroupLenType")
    offt = g["Group/GroupOffsetType"][:n]
    log("read GroupOffsetType")
    m200 = g["Group/Group_M_Crit200"][:n].astype(np.float64) * 1e10 / h
    log("read Group_M_Crit200")
len5 = lent[:, 5].astype(np.int64)
off5 = offt[:, 5].astype(np.int64)
del lent, offt
covered = int(len5.sum())
log(f"groups read {n}/{ng}; groups w/ BH {int((len5>0).sum())}; BHs covered {covered}/{nbh}")

band = (m200 >= 10**10.5) & (m200 < 10**11.5) & (len5 > 0)
gids = np.nonzero(band)[0]
log(f"band groups with BH: {gids.size}")

# dominant BH per group, vectorized over the (small) per-group slices
fields = ("BH_Mdot", "BH_MdotBondi", "BH_MdotEddington", "BH_Pressure",
          "BH_Mass", "BH_CumEgyInjection_RM", "BH_CumEgyInjection_QM")
out = {k: np.empty(gids.size, dtype=np.float64) for k in fields}
bm = p5["BH_Mass"]
for i, gid in enumerate(gids):
    a, b = off5[gid], off5[gid] + len5[gid]
    k = a + int(np.argmax(bm[a:b]))
    for f_ in fields:
        out[f_][i] = p5[f_][k]
log("dominant-BH extraction done")

lam = np.where(out["BH_MdotEddington"] > 0, out["BH_Mdot"] / out["BH_MdotEddington"], 0.0)
S = np.where(out["BH_MdotBondi"] > 0, out["BH_Mdot"] / out["BH_MdotBondi"], np.nan)
live = (lam > 0) & np.isfinite(S)
log(f"live: {int(live.sum())}")
print("frac with radio-mode history (CumEgyInjection_RM>0):",
      float(np.mean(out["BH_CumEgyInjection_RM"][live] > 0)), flush=True)

edges = np.logspace(-3.2, -0.4, 15)
xc = np.sqrt(edges[1:] * edges[:-1])
print(f"\n{'lam_c':>9} {'N':>7} {'med S':>7} {'frac S<0.9':>11} {'frac S<0.5':>11}", flush=True)
for a, b, x in zip(edges[:-1], edges[1:], xc):
    m = live & (lam >= a) & (lam < b)
    if m.sum() < 25:
        continue
    print(f"{x:9.4f} {int(m.sum()):7d} {np.median(S[m]):7.3f} "
          f"{np.mean(S[m] < 0.9):11.3f} {np.mean(S[m] < 0.5):11.3f}", flush=True)

np.savez(OUT, lam=lam, S=S, gid=gids, m200=m200[gids], **{k.lower(): v for k, v in out.items()})
log(f"saved {OUT}")
