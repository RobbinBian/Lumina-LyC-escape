#!/usr/bin/env python3
"""Minimal test of why the r_src slope reverses sign with halo mass.

The slopes figure shows d ln f_esc / d ln r_src climbing to +0.16 in
logM 9.0-9.5 haloes by z=4.75 while falling to -0.18 in logM 11.0-11.6, both
from zero at z~8. The conjectured geometry is: in a one-star halo, an offset
source simply sits farther from the dense neutral gas at the centre, so its
photons see less HI; in a massive halo, the centre is the feedback-cleared
(AGN-ionized) region, so an offset source instead sits toward the neutral
outskirts. Both halves reduce to one measurable statement about where the
neutral gas is relative to the source.

Test: for haloes in the two mass windows, split by r_src quartile, measure
the neutral gas mass within 0.2 R200 (and 0.5 R200) around (a) the
photon-weighted source centroid and (b) the halo centre, straight from
PartType0. If the conjecture holds, the source-to-centre neutral-mass ratio
should fall with r_src in the low-mass window and rise with it in the
high-mass window. snap121 (z=4.75) carries the effect; snap057 (z=8.9),
where both slopes are consistent with zero, is the control.

The source centroid is rebuilt with the same particle-ID join used by
build_full_rsrc_cache.py (which stores only |cen|, not the vector), and the
gas is read with the offset-ordered slice pattern of
verify_gas_neutral_fraction.py.

Usage:
  python test_rsrc_gas_mechanism.py --snap 121
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path, get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = (Path(__file__).resolve().parents[2] / "figures" /
           "_intermediate_cache" / "modern_astrophysics_series")
VARIANT = "dustfree"
SLAB = 30_000_000
N_SAMPLE = 300
RADII = (0.2, 0.5)          # in units of R200
# (label, m_lo, m_hi, min stars) -- matching the slopes figure's selection
WINDOWS = (("low", 9.0, 9.5, 1), ("high", 11.0, 11.5, 10))   # nested in fig21c bands
SEED = 20260826


def build_centroids(snap):
    """Per-block source centroid displacement vector, plus per-block info."""
    t0 = time.time()
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5", "r") as f:
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        pids = np.asarray(f["stars/particle_ids"], dtype=np.int64)
        w = np.asarray(f["stars/Ndot_int"], dtype=np.float64)
        gid_main = np.asarray(f["gid"], dtype=np.int64)
        fesc = np.asarray(f["f_esc"], dtype=np.float64)
        m200 = np.asarray(f["M_200"], dtype=np.float64) * 1e10 / f.attrs["HubbleParam"]
        box = float(f.attrs["BoxSize"])
    n_star, n_blk = pids.size, sg.size
    print(f"  snap{snap:03d}: {n_blk:,} blocks, {n_star:,} stars", flush=True)

    order = np.argsort(pids, kind="stable")
    pid_sorted = pids[order]
    pos = np.full((n_star, 3), np.nan)
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_path, "r") as s:
        id_ds = s["PartType4/ParticleIDs"]
        ic_ds = s["PartType4/IntCoordinates"]
        n_tot = id_ds.shape[0]
        for a in range(0, n_tot, SLAB):
            b = min(a + SLAB, n_tot)
            ids = np.asarray(id_ds[a:b], dtype=np.int64)
            hit = np.searchsorted(pid_sorted, ids)
            ok = hit < n_star
            ok[ok] &= pid_sorted[hit[ok]] == ids[ok]
            if np.any(ok):
                ic = np.asarray(ic_ds[a:b][ok], dtype=np.float64)
                pos[order[hit[ok]]] = ic / 2.0**32 * box
    print(f"  star positions joined ({time.time()-t0:.0f}s)", flush=True)

    with h5py.File(get_groupcat_path(snap), "r") as g:
        gpos = np.asarray(g["Group/GroupPos"], dtype=np.float64)
        r200 = np.asarray(g["Group/Group_R_Crit200"], dtype=np.float64)

    counts = np.diff(off)
    blk = np.repeat(np.arange(n_blk, dtype=np.int64), counts)
    centre = gpos[sg[blk]]
    dr = pos - centre
    dr -= box * np.round(dr / box)
    good = np.isfinite(dr[:, 0]) & np.isfinite(w) & (w > 0.0)
    sum_w = np.zeros(n_blk)
    sum_wr = np.zeros((n_blk, 3))
    np.add.at(sum_w, blk[good], w[good])
    for k in range(3):
        np.add.at(sum_wr[:, k], blk[good], (w * dr[:, k])[good])
    with np.errstate(invalid="ignore", divide="ignore"):
        cen = sum_wr / np.maximum(sum_w, 1e-300)[:, None]
        rv = r200[sg]
        r_src = np.where((sum_w > 0) & (rv > 0),
                         np.linalg.norm(cen, axis=1) / np.maximum(rv, 1e-300),
                         np.nan)
    return dict(sg=sg, cen=cen, r_src=r_src, counts=counts,
                gid_main=gid_main, fesc=fesc, m200=m200, box=box,
                gpos=gpos, r200=r200)


def measure_gas(snap, gids, src_point, ctx):
    """Neutral gas mass within RADII*R200 around source point and centre."""
    with h5py.File(get_groupcat_path(snap), "r") as g:
        off0 = np.asarray(g["Group/GroupOffsetType"][:, 0], dtype=np.int64)
        len0 = np.asarray(g["Group/GroupLenType"][:, 0], dtype=np.int64)
    box = ctx["box"]
    n = gids.size
    out = {f"mhi_src_{r}": np.full(n, np.nan) for r in RADII}
    out.update({f"mhi_cen_{r}": np.full(n, np.nan) for r in RADII})
    out["mhi_tot"] = np.full(n, np.nan)
    out["ncell"] = np.zeros(n, dtype=np.int64)

    order = np.argsort(off0[gids])
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    t0 = time.time()
    with h5py.File(snap_path, "r", rdcc_nbytes=512 * 1024 * 1024,
                   rdcc_nslots=100003) as s:
        ic_ds = s["PartType0/IntCoordinates"]
        m_ds = s["PartType0/Masses"]
        hii_ds = s["PartType0/HII_Fraction"]
        n_gas = m_ds.shape[0]
        for j, i in enumerate(order):
            gid = int(gids[i])
            a, L = int(off0[gid]), int(len0[gid])
            if L <= 0 or a >= n_gas:
                continue
            b = min(a + L, n_gas)
            gp = np.asarray(ic_ds[a:b], dtype=np.float64) / 2.0**32 * box
            gm = np.asarray(m_ds[a:b], dtype=np.float64)
            xhi = 1.0 - np.asarray(hii_ds[a:b], dtype=np.float64)
            mhi = gm * np.clip(xhi, 0.0, 1.0)
            centre = ctx["gpos"][gid]
            rv = ctx["r200"][gid]
            d_cen = gp - centre
            d_cen -= box * np.round(d_cen / box)
            d_src = gp - src_point[i]
            d_src -= box * np.round(d_src / box)
            rc = np.linalg.norm(d_cen, axis=1)
            rs = np.linalg.norm(d_src, axis=1)
            out["mhi_tot"][i] = mhi.sum()
            out["ncell"][i] = L
            for r in RADII:
                out[f"mhi_cen_{r}"][i] = mhi[rc < r * rv].sum()
                out[f"mhi_src_{r}"][i] = mhi[rs < r * rv].sum()
            if (j + 1) % 200 == 0:
                print(f"    {j+1}/{n} haloes ({time.time()-t0:.0f}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    ctx = build_centroids(a.snap)
    sg, r_src, counts = ctx["sg"], ctx["r_src"], ctx["counts"]
    gid_main, fesc, m200 = ctx["gid_main"], ctx["fesc"], ctx["m200"]
    lm = np.log10(np.clip(m200, 1.0, None))

    # block -> main-row alignment (stars/gid is a permutation of gid)
    o = np.argsort(sg)
    loc = np.searchsorted(sg[o], gid_main)
    ok = loc < sg.size
    ok[ok] &= sg[o][loc[ok]] == gid_main[ok]
    rows = o[loc[ok]]
    r_src_m = np.full(gid_main.size, np.nan)
    nstar_m = np.zeros(gid_main.size)
    cen_m = np.full((gid_main.size, 3), np.nan)
    r_src_m[ok] = r_src[rows]
    nstar_m[ok] = counts[rows]
    cen_m[ok] = ctx["cen"][rows]

    results = {}
    for label, m_lo, m_hi, min_star in WINDOWS:
        sel = ((lm >= m_lo) & (lm < m_hi) & (nstar_m >= min_star)
               & np.isfinite(r_src_m) & np.isfinite(fesc))
        idx = np.flatnonzero(sel)
        if idx.size < 4 * N_SAMPLE:
            print(f"  [skip] {label}: only {idx.size} haloes", flush=True)
            continue
        q = r_src_m[idx]
        p25, p75 = np.percentile(q, [25, 75])
        for qlab, mask in (("loQ", q <= p25), ("hiQ", q >= p75)):
            pool = idx[mask]
            take = rng.choice(pool, size=min(N_SAMPLE, pool.size), replace=False)
            src_point = ctx["gpos"][gid_main[take]] + cen_m[take]
            print(f"  {label}/{qlab}: {take.size} haloes, "
                  f"median r_src={np.median(r_src_m[take]):.3f}, "
                  f"median f_esc={np.median(fesc[take]):.3f}", flush=True)
            gas = measure_gas(a.snap, gid_main[take], src_point, ctx)
            gas["gid"] = gid_main[take]
            gas["fesc"] = fesc[take]
            gas["r_src"] = r_src_m[take]
            results[f"{label}_{qlab}"] = gas

    # ---- report -------------------------------------------------------
    print(f"\n=== snap{a.snap:03d} summary: median M_HI(<r x R200) around "
          "source vs centre")
    for key, gas in results.items():
        line = f"  {key:8s} n={gas['gid'].size:4d}  f_esc={np.median(gas['fesc']):.3f}"
        for r in RADII:
            ms, mc = gas[f"mhi_src_{r}"], gas[f"mhi_cen_{r}"]
            g = np.isfinite(ms) & np.isfinite(mc) & (mc > 0)
            ratio = np.median(ms[g] / mc[g]) if g.sum() > 20 else np.nan
            zero_s = 100 * np.mean(ms[np.isfinite(ms)] == 0)
            line += (f"  [r={r}] ratio={ratio:.3f} "
                     f"(src=0: {zero_s:.0f}%)")
        print(line, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"rsrc_gas_mechanism_snap{a.snap:03d}_v1.npz"
    flat = {}
    for key, gas in results.items():
        for k, v in gas.items():
            flat[f"{key}__{k}"] = v
    np.savez_compressed(out, **flat)
    print(f"[write] {out}", flush=True)


if __name__ == "__main__":
    main()
