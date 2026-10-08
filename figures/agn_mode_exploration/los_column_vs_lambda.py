#!/usr/bin/env python3
"""Aaron's reduction of the phase triptych: the columns the photons traverse.

fig21p argues "ionization, not evacuation" by watching gas mass slide across
a stationary x_HI(T, n) surface. This makes that quantitative with the
sightline quantities his note defines:

    N_HI^(LOS,star) = int rho x_HI dl        along rays from each star
    N_HI^(LOS)      = sum_star Ndot_int^star N_HI^(LOS,star) / sum Ndot_int

i.e. the luminosity-weighted neutral column the halo's own ionizing output
sees, NOT the volume-weighted mean density the phase diagram implicitly
reports (his sketch contrasts the two). Alongside it, the same integral of
total hydrogen N_H, their ratio, and the column-weighted temperature.

The verdict the three curves deliver: evacuation lowers N_H; ionization
lowers N_HI (and the N_HI/N_H ratio) at fixed N_H; heating shows in <T>.

Also stores each halo's L_bol from the simulation's own AGN radiation model
(RT_get_agn_luminosity, ported verbatim). This build (BH_ADIOS_WIND_WITH_
QUASARTHRESHOLD, RadioFeedbackFactor = 1.0 so the ADAF branch is exactly
zero) makes it a switch: L_bol = (1 - 0.1) * 0.2 * mdot c^2 for
mdot/mdot_Edd(eps=0.2) > QuasarThreshold = 0.002, times the Hopkins+07
obscuration 0.3 (L/1e46)^0.07, and zero below -- Aaron's "what is
L_bol(lambda_Edd) proportional to" question, answered from the snapshot's
Config/Parameters attrs. The plot renders the panels against lambda_Edd and
against L_bol, to separate ionization from thermal feedback as the driver
of the higher f_esc at higher lambda_Edd.

Sample and conventions follow gas_tn_grid_allz.py: band halos
10^10.5-11.5 Msun, brightest BH per group, unthrottled
(Mdot/MdotBondi > 0.95), lambda_Edd bins LAM_EDGES. Rays are integrated
from each star's position to R200 by nearest-cell marching over the halo's
own FoF gas (batched cKDTree queries, step = 0.4 local cell radii).
Star-forming (effective-EoS) cells contribute to N_H but carry x_HI = 0,
the same "transparent by construction" convention the paper applies
everywhere, and are excluded from <T>, whose EoS value is a subgrid model
temperature. Stars are importance-sampled proportional to their BPASS
Ndot_int (32 draws with replacement), so the equal-weight mean over draws
estimates the luminosity-weighted mean; 4 rays per unique star.

Usage:
  python los_column_vs_lambda.py            # measure + plot (SLURM)
  python los_column_vs_lambda.py --plot-only
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from compute_group_uv_luminosity import (  # noqa: E402
    build_bpass_tables, bilinear_lookup, cosmic_time_gyr,
)

SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
SNAP = 121
MASS_LO, MASS_HI = 10.5, 11.5
LAM_EDGES = np.logspace(-2.2, -0.4, 19)   # same axis as the triptych cube
# 1000/bin over 18 bins. The measured halo-to-halo scatter is 0.77 dex in
# log10 N_HI, so this puts the standard error on each bin's median at
# 0.03 dex, well inside any trend worth claiming. The 569k available halos
# are not the constraint; wall time is.
HALOS_PER_BIN = 1000
N_PROC = 8
N_BLOCKS = 96         # >> N_PROC so stragglers cannot stall the tail
# Ray budget. The scalar columns were already converged at 32x4 (single-halo
# estimator noise 0.237 dex against 0.771 dex halo-to-halo scatter); these
# numbers are set by the phase cube, where the ray count IS the sample count
# per (n, T) bin and 128 rays/halo rendered as speckle beside the 1.1e8-cell
# mass cube.
#
# Spend it on directions, not on draws. The draws are deduplicated
# (`uniq`), and a halo's ionizing output is dominated by a handful of stars:
# measured over 40 halos, the median halo has 145 star particles but an
# effective count 1/sum(p^2) of only 3.7, so 32 draws already reach a median
# 7 distinct stars and 128 draws reach only 12. Raising N_DRAWS 4x therefore
# bought 1.08x more populated phase-cube cells, which is why the first
# attempt at this ran in 80 s and changed almost nothing. N_RAYS multiplies
# the ray count directly and has no such ceiling.
N_DRAWS = 32          # luminosity-weighted star draws per halo
N_RAYS = 64           # directions per unique drawn star
STEP_FRAC = 0.4       # step, in units of the local cell radius
MAX_STEPS = 4000
SEED = 2026

GAMMA_M1, PROTONMASS, BOLTZMANN, UNIT_V2 = 2.0 / 3.0, 1.67262192e-24, 1.380649e-16, 1.0e10
MU = 4.0 / (8.0 - 5.0 * 0.24)
H_FRAC = 0.76
RHO_CGS = 1.989e43 / 3.085678e21**3
KPC_CM = 3.085678e21
HUBBLE_LOCAL = 0.6766
MSUN_UNIT = 1.0e10 / HUBBLE_LOCAL

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def most_bound_tag(f, fof_path, hi):
    """SubhaloIDMostbound of each group's central subhalo, cached to disk.

    SubhaloIDMostbound is contiguous and uncompressed (2.0 GB over 2.5x10^8
    rows), and h5py fancy-indexing it with the ~10^6 scattered central-subhalo
    rows degenerates into near element-by-element reads: a first attempt at
    that had not finished one snapshot after 90 minutes. Reading the column
    straight through and indexing in memory costs a few GB and seconds. The
    result is cached per snapshot so even that happens only once.
    """
    snap_tag = Path(fof_path).stem.split("_")[-1]
    cache = DATA / f"mostbound_{snap_tag}.npy"
    if cache.exists():
        cached = np.load(cache)
        if cached.size >= hi:
            return cached[:hi]
    t = time.time()
    full_first = f["Group/GroupFirstSub"][:]
    full_nsub = f["Group/GroupNsubs"][:]
    has = (full_nsub > 0) & (full_first >= 0)
    mb_all = f["Subhalo/SubhaloIDMostbound"][:]      # sequential, not fancy
    out = np.zeros(full_first.size, dtype=np.uint64)
    out[has] = mb_all[full_first[has]]
    del mb_all
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    log(f"built most-bound tag cache for snap{snap_tag} "
        f"({out.size:,} groups, {time.time()-t:.0f}s)")
    return out[:hi]


def select_halos(fof_path, snap_path):
    """Band, unthrottled halos with lambda, plus the offsets ray-tracing needs."""
    with h5py.File(fof_path, "r") as f:
        h = float(f["Parameters"].attrs["HubbleParam"])
        z = float(f["Header"].attrs["Redshift"])
        box = float(f["Header"].attrs["BoxSize"])
        m200 = f["Group/Group_M_Crit200"][:].astype(np.float64) * 1e10 / h
        band = np.nonzero((m200 >= 10.0**MASS_LO) & (m200 < 10.0**MASS_HI))[0]
        hi = int(band.max()) + 1
        lent = f["Group/GroupLenType"][:hi]
        offt = f["Group/GroupOffsetType"][:hi]
        pos_g = f["Group/GroupPos"][:hi].astype(np.float64)
        r200 = f["Group/Group_R_Crit200"][:hi].astype(np.float64)
        m200 = m200[:hi]
        gsfr = f["Group/GroupSFR"][:hi].astype(np.float64)   # Msun/yr
        mostbound = most_bound_tag(f, fof_path, hi)
    gsel = band[(lent[band, 5] > 0) & (lent[band, 0] > 50) & (lent[band, 4] > 0)]

    with h5py.File(snap_path, "r") as f:
        bm = f["PartType5"]["BH_Mass"][:].astype(np.float64)
        bmdot = f["PartType5"]["BH_Mdot"][:].astype(np.float64)
        bbondi = f["PartType5"]["BH_MdotBondi"][:].astype(np.float64)
        bedd = f["PartType5"]["BH_MdotEddington"][:].astype(np.float64)
        bid = f["PartType5"]["ParticleIDs"][:]
    off5, len5 = offt[:, 5].astype(np.int64), lent[:, 5].astype(np.int64)
    idx = np.array([off5[g] + int(np.argmax(bm[off5[g]:off5[g] + len5[g]])) for g in gsel])
    lam = np.where(bedd[idx] > 0, bmdot[idx] / bedd[idx], 0.0)
    S = np.where(bbondi[idx] > 0, bmdot[idx] / bbondi[idx], np.nan)
    lbol = rt_agn_lbol(bmdot[idx], bm[idx], h)
    keep = np.isfinite(S) & (S > 0.95) & (lam > 0)
    bhid = bid[idx][keep]                 # dominant BH, kept for diagnostics
    gsel, lam, lbol = gsel[keep], lam[keep], lbol[keep]
    # Halo identity across snapshots for the paired experiment.
    haloid = mostbound[gsel]
    log(f"z={z:.3f}: {gsel.size} unthrottled band halos with stars, "
        f"{int((lbol > 0).sum())} with AGN radiation on, "
        f"{int((haloid > 0).sum())} with a most-bound tag")
    return dict(h=h, z=z, box=box, gids=gsel, lam=lam, lbol=lbol, bhid=bhid,
                haloid=haloid, sfr=gsfr[gsel], lent=lent, offt=offt,
                pos=pos_g, r200=r200, m200=m200)


# --- RT_get_agn_luminosity, ported verbatim for this build ------------------
# BH_ADIOS_WIND + BH_ADIOS_WIND_WITH_QUASARTHRESHOLD (snapshot Config), so
# the threshold is QuasarThreshold; RadioFeedbackFactor = 1.0 makes
# ADAFparam1 = 0 and the sub-threshold branch exactly dark. Parameter values
# from the snapshot's Parameters attrs (the authoritative source).
EPS_R = 0.2                 # BlackHoleRadiativeEfficiency
FEEDBACK_FACTOR = 0.1       # BlackHoleFeedbackFactor
QUASAR_THRESHOLD = 0.002
OBSC_FACTOR, OBSC_SLOPE = 0.3, 0.07
G_CGS, C_CGS, SIGMA_T = 6.6743e-8, 2.99792458e10, 6.6524587e-25
UNIT_MASS_G, UNIT_TIME_S = 1.989e43, 3.085678e21 / 1.0e5


def rt_agn_lbol(bh_mdot, bh_mass, h):
    """Bolometric AGN luminosity [erg/s] as the simulation computed it."""
    medd_code = (4.0 * np.pi * G_CGS * C_CGS * PROTONMASS
                 / (EPS_R * C_CGS**2 * SIGMA_T)) * bh_mass * UNIT_TIME_S / h
    mdot_in_edd = np.where(medd_code > 0, bh_mdot / medd_code, 0.0)
    mdot_cgs = bh_mdot * UNIT_MASS_G / UNIT_TIME_S
    lbol = np.where(mdot_in_edd > QUASAR_THRESHOLD,
                    (1.0 - FEEDBACK_FACTOR) * EPS_R * mdot_cgs * C_CGS**2, 0.0)
    return np.where(lbol > 0,
                    lbol * OBSC_FACTOR * (lbol / 1.0e46) ** OBSC_SLOPE, 0.0)


def subsample(meta, rng):
    """Up to HALOS_PER_BIN halos per lambda bin, uniform within the bin."""
    lam = meta["lam"]
    lb = np.digitize(lam, LAM_EDGES) - 1
    lb[(lam < LAM_EDGES[0]) | (lam >= LAM_EDGES[-1])] = -1
    take = []
    for b in range(LAM_EDGES.size - 1):
        pool = np.nonzero(lb == b)[0]
        if pool.size > HALOS_PER_BIN:
            pool = rng.choice(pool, HALOS_PER_BIN, replace=False)
        take.append(pool)
    take = np.concatenate(take)
    log(f"sampled {take.size} halos over {LAM_EDGES.size-1} lambda bins")
    return take


# Phase-plane grid for the path-weighted tallies, matched bin for bin to the
# cubes of gas_tn_grid_allz.py and gas_tn_eos_grid_allz.py so the two
# weightings can be shown in the same figure. The density axis runs to the
# EoS cube's 10^2, not the non-EoS cube's 10^1: rays cross star-forming cells
# denser than that, and stopping at 10^1 lost up to 39% of one test halo's
# N_H off the grid. N_HI is unaffected either way, since EoS cells carry
# x_HI = 0 by the convention used throughout, which is why the N_HI closure
# check passed to 1e-7 while N_H did not.
PH_LOGT = np.arange(3.00, 6.51, 0.05)
PH_LOGN = np.arange(-3.00, 2.01, 0.05)


def empty_phase():
    s = (PH_LOGT.size - 1, PH_LOGN.size - 1)
    return {"NH": np.zeros(s), "NHI": np.zeros(s)}


def trace_halo(p0, p4, meta, g, ndot_grid, rng, phase=None):
    """Luminosity-weighted LOS columns for one halo, or None if unusable.

    With `phase` supplied, also tallies each ray step's contribution to N_H
    and to N_HI into (log T, log n_H) bins. That is the photon-path weighting
    Aaron's note asks for, as against the gas-mass weighting the phase
    triptych currently shows: it says which phase actually supplies the
    column the escaping photons have to cross, rather than which phase holds
    the mass. It rides along on the marching that is happening anyway.
    """
    h, box, a = meta["h"], meta["box"], 1.0 / (1.0 + meta["z"])
    INT2POS = box / 2.0**32
    center = meta["pos"][g]
    r200 = float(meta["r200"][g])
    o0, l0 = int(meta["offt"][g, 0]), int(meta["lent"][g, 0])
    o4, l4 = int(meta["offt"][g, 4]), int(meta["lent"][g, 4])

    # --- stars: BPASS Ndot per particle, importance-sample the draws
    aform = p4["GFM_StellarFormationTime"][o4:o4 + l4].astype(np.float64)
    real = aform > 0
    if not real.any():
        return None
    minit = p4["GFM_InitialMass"][o4:o4 + l4].astype(np.float64)[real] * MSUN_UNIT
    zmet = p4["GFM_Metallicity"][o4:o4 + l4].astype(np.float64)[real]
    spos = p4["IntCoordinates"][o4:o4 + l4].astype(np.float64)[real] * INT2POS
    age_gyr = np.maximum(cosmic_time_gyr(a) - cosmic_time_gyr(aform[real]), 1e-4)
    log_age = np.log10(age_gyr * 1e9)
    ndot = bilinear_lookup(log_age, zmet, *ndot_grid) * minit
    wsum = ndot.sum()
    if wsum <= 0:
        return None
    draws = rng.choice(ndot.size, N_DRAWS, replace=True, p=ndot / wsum)
    uniq, inv = np.unique(draws, return_inverse=True)

    # --- gas: the halo's own FoF cells
    gpos = p0["IntCoordinates"][o0:o0 + l0].astype(np.float64) * INT2POS
    dens = p0["Density"][o0:o0 + l0].astype(np.float64)
    mass = p0["Masses"][o0:o0 + l0].astype(np.float64)
    hii = p0["HII_Fraction"][o0:o0 + l0].astype(np.float64)
    u = p0["InternalEnergy"][o0:o0 + l0].astype(np.float64)
    sfr = p0["StarFormationRate"][o0:o0 + l0]
    for arr in (gpos, spos):
        d = arr - center
        d -= box * np.round(d / box)
        arr[:] = center + d
    nH = dens * (H_FRAC * RHO_CGS * h**2 / PROTONMASS / a**3)   # cm^-3 physical
    xhi = np.where(sfr > 0, 0.0, np.clip(1.0 - hii, 0.0, 1.0))
    temp = GAMMA_M1 * u * UNIT_V2 * MU * PROTONMASS / BOLTZMANN
    noneos = (sfr <= 0).astype(np.float64)
    rcell = (3.0 * (mass / dens) / (4.0 * np.pi)) ** (1.0 / 3.0)  # code units
    tree = cKDTree(gpos)

    # --- rays: every unique drawn star, N_RAYS random directions, in lockstep
    nray = uniq.size * N_RAYS
    dirs = rng.normal(size=(nray, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    P = np.repeat(spos[uniq], N_RAYS, axis=0).copy()
    len_to_cm = a / h * KPC_CM
    NH = np.zeros(nray)
    NHI = np.zeros(nray)
    TnHdl = np.zeros(nray)
    nHdl_ne = np.zeros(nray)
    alive = np.ones(nray, bool)
    minstep = r200 / MAX_STEPS
    if phase is not None:
        shp = (PH_LOGT.size - 1, PH_LOGN.size - 1)
        cube_NH = np.zeros(shp)
        cube_NHI = np.zeros(shp)
        # Cell coordinates on the phase grid, computed once for the halo.
        it_all = np.digitize(np.log10(np.maximum(temp, 1.0)), PH_LOGT) - 1
        in_all = np.digitize(np.log10(np.maximum(nH, 1e-30)), PH_LOGN) - 1
        on_grid = ((it_all >= 0) & (it_all < shp[0])
                   & (in_all >= 0) & (in_all < shp[1]))
        flat_all = it_all * shp[1] + in_all
        # Each ray carries the multiplicity of the star that emitted it. The
        # scalar columns get their luminosity weighting from how often a star
        # was drawn, so tallying every ray equally here would silently give an
        # equal-weight-per-star cube that does not match them.
        ray_w = np.repeat(np.bincount(inv, minlength=uniq.size).astype(float),
                          N_RAYS)
    for _ in range(MAX_STEPS):
        if not alive.any():
            break
        _, ci = tree.query(P[alive])
        step = np.maximum(STEP_FRAC * rcell[ci], minstep)
        dl = step * len_to_cm
        n_here = nH[ci]
        ia = np.nonzero(alive)[0]
        NH[ia] += n_here * dl
        NHI[ia] += n_here * xhi[ci] * dl
        TnHdl[ia] += temp[ci] * n_here * noneos[ci] * dl
        nHdl_ne[ia] += n_here * noneos[ci] * dl
        if phase is not None:
            keep = on_grid[ci]
            if keep.any():
                fl = flat_all[ci][keep]
                w = ray_w[ia][keep]
                np.add.at(cube_NH.reshape(-1), fl, (n_here * dl)[keep] * w)
                np.add.at(cube_NHI.reshape(-1), fl,
                          (n_here * xhi[ci] * dl)[keep] * w)
        P[alive] += dirs[alive] * step[:, None]
        alive[ia] = ((P[ia] - center) ** 2).sum(axis=1) < r200**2

    per_star = lambda q: q.reshape(uniq.size, N_RAYS).mean(axis=1)  # noqa: E731
    s_NH, s_NHI = per_star(NH), per_star(NHI)
    s_T = per_star(np.where(nHdl_ne > 0, TnHdl / np.maximum(nHdl_ne, 1e-30), np.nan))
    if phase is not None:
        # Normalize the (n_H, T) tallies the same way the scalars are: each
        # unique star averaged over its rays, then luminosity-weighted by
        # taking the mean over the importance-sampled draws. Dividing by
        # (N_RAYS * N_DRAWS) is that, because every draw contributes the same
        # number of rays.
        phase["NH"] += cube_NH / float(N_RAYS * N_DRAWS)
        phase["NHI"] += cube_NHI / float(N_RAYS * N_DRAWS)
    return (s_NH[inv].mean(), s_NHI[inv].mean(), np.nanmean(s_T[inv]),
            int(alive.sum()))


# Per-halo cost is dominated by reading that halo's gas out of the snapshot,
# not by the ray marching (3.18 s/halo cold against 0.15 s warm), so the way
# to more halos is parallel I/O. Processes, not threads: HDF5's internal lock
# serializes thread pools, while each process gets its own handle. Workers
# inherit META by fork (copy-on-write) rather than pickling it, since the
# offset and length tables run to tens of MB.
META = None


def _init_worker():
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    g = build_bpass_tables()
    _W["ndot_grid"] = (g[0], g[1], g[3])
    _W["f"] = h5py.File(SIMDIR / f"snap_{SNAP:03d}.hdf5", "r")
    _W["p0"], _W["p4"] = _W["f"]["PartType0"], _W["f"]["PartType4"]


_W = {}


def _work(job):
    idxs, seed = job
    rng = np.random.default_rng(seed)
    out, unfinished = [], 0
    nlam = LAM_EDGES.size - 1
    shp = (PH_LOGT.size - 1, PH_LOGN.size - 1)
    cube = {"NH": np.zeros((nlam,) + shp), "NHI": np.zeros((nlam,) + shp)}
    for i in idxs:
        g = int(META["gids"][i])
        # Path-weighted phase tallies, kept per lambda bin so the triptych's
        # columns can be rebuilt from them.
        b = int(np.digitize(META["lam"][i], LAM_EDGES) - 1)
        ph = empty_phase() if 0 <= b < nlam else None
        res = trace_halo(_W["p0"], _W["p4"], META, g, _W["ndot_grid"], rng,
                         phase=ph)
        if res is None:
            continue
        nh, nhi, tcol, n_alive = res
        unfinished += n_alive
        if ph is not None:
            cube["NH"][b] += ph["NH"]
            cube["NHI"][b] += ph["NHI"]
        out.append((META["lam"][i], nh, nhi, tcol, META["m200"][g],
                    META["lbol"][i]))
    return out, unfinished, cube


def measure():
    global META
    rng = np.random.default_rng(SEED)
    snap = SIMDIR / f"snap_{SNAP:03d}.hdf5"
    fof = SIMDIR / f"fof_subhalo_tab_{SNAP:03d}.hdf5"
    META = select_halos(fof, snap)
    pick = subsample(META, rng)
    # Offset order keeps each worker's reads local to one stretch of the file.
    order = pick[np.argsort(META["offt"][META["gids"][pick], 0])]
    blocks = [(b, SEED + 1 + j) for j, b in enumerate(np.array_split(order, N_BLOCKS))
              if b.size]
    log(f"tracing {order.size} halos in {len(blocks)} blocks on {N_PROC} processes")

    rows, unfinished, done = [], 0, 0
    nlam = LAM_EDGES.size - 1
    shp = (PH_LOGT.size - 1, PH_LOGN.size - 1)
    ph_NH = np.zeros((nlam,) + shp)
    ph_NHI = np.zeros((nlam,) + shp)
    ph_n = np.zeros(nlam)
    with mp.get_context("fork").Pool(N_PROC, initializer=_init_worker) as pool:
        for out, unf, cube in pool.imap_unordered(_work, blocks):
            rows.extend(out)
            unfinished += unf
            ph_NH += cube["NH"]
            ph_NHI += cube["NHI"]
            done += 1
            log(f"  block {done}/{len(blocks)} done, {len(rows)} halos so far")
    rows = np.array(rows)
    ph_n = np.histogram(rows[:, 0], bins=LAM_EDGES)[0].astype(float)
    log(f"done: {rows.shape[0]} halos, {unfinished} rays hit MAX_STEPS unfinished")
    out = DATA / f"los_columns_vs_lambda_snap{SNAP:03d}.npz"
    np.savez(out, z=META["z"], lam=rows[:, 0], NH=rows[:, 1], NHI=rows[:, 2],
             Tcol=rows[:, 3], m200=rows[:, 4], lbol=rows[:, 5],
             lam_edges=LAM_EDGES,
             # Path-weighted phase cubes for the reweighted triptych, summed
             # over the halos of each lambda bin. Divide by ph_n for a
             # per-halo mean, or normalize each panel to its own sum for the
             # fractional view the triptych uses.
             ph_NH=ph_NH, ph_NHI=ph_NHI, ph_nhalo=ph_n,
             ph_logT_edges=PH_LOGT, ph_logn_edges=PH_LOGN)
    log(f"saved {out}")


def band(ax, x, q, edges, color, label):
    lb = np.digitize(x, edges) - 1
    xc = np.sqrt(edges[1:] * edges[:-1])
    med, lo, hi, xs = [], [], [], []
    for b in range(edges.size - 1):
        v = q[(lb == b) & np.isfinite(q)]
        if v.size < 20:
            continue
        p = np.percentile(v, [16, 50, 84])
        xs.append(xc[b]), lo.append(p[0]), med.append(p[1]), hi.append(p[2])
    xs = np.array(xs)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(xs, med, color=color, lw=2.2, label=label)


def render(x, edges, xlabel, NH, NHI, T, z, out, extra=None):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), constrained_layout=True)
    a0, a1, a2 = axes
    band(a0, x, NH, edges, "#555555", r"$N_{\rm H}$")
    band(a0, x, NHI, edges, "#c1341c", r"$N_{\rm HI}$")
    a0.set_yscale("log"), a0.set_ylabel(r"column density [cm$^{-2}$]")
    a0.legend(frameon=False, loc="center left")
    band(a1, x, NHI / NH, edges, "#1f4e9c", None)
    a1.set_yscale("log"), a1.set_ylabel(r"$N_{\rm HI}/N_{\rm H}$")
    band(a2, x, T, edges, "#b06f00", None)
    a2.set_yscale("log"), a2.set_ylabel(r"$\langle T\rangle_{\rm col}$ [K]")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    if extra is not None:
        extra(a0)
    fig.suptitle(rf"$z={z:.2f}$   "
                 r"$\dot N_{\rm int}$-weighted LOS columns, star $\to R_{200}$",
                 fontsize=10)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[write] {out}", flush=True)


def plot():
    d = np.load(DATA / f"los_columns_vs_lambda_snap{SNAP:03d}.npz")
    lam, NH, NHI, T = d["lam"], d["NH"], d["NHI"], d["Tcol"]
    lbol = d["lbol"]
    z = float(d["z"])

    # The plotted lambda range starts at 10^-2.2 = 0.0063, entirely above
    # QuasarThreshold = 0.002, so every halo here is already radiating and an
    # "AGN radiation on" fraction would be a flat line at unity. The on/off
    # switch sits below the range this sample can populate. Within the range
    # L_bol is therefore strictly proportional to lambda_Edd * M_BH (times the
    # weak 0.07 obscuration slope), which is the answer to "what is
    # L_bol(lambda_Edd) proportional to": no transition, just the BH mass
    # spread separating the two x axes below.
    on = lbol > 0
    print(f"[info] AGN radiating in {100*on.mean():.1f}% of the sample "
          f"(lambda range {lam.min():.4f}-{lam.max():.4f}, "
          f"QuasarThreshold {QUASAR_THRESHOLD})", flush=True)

    render(lam, LAM_EDGES, r"$\lambda_{\rm Edd}$", NH, NHI, T, z,
           HERE / "fig21r_los_columns_vs_lambda.png")

    if on.sum() > 100:
        le = np.logspace(np.log10(lbol[on].min()), np.log10(lbol[on].max()), 13)
        render(lbol[on], le, r"$L_{\rm bol}^{\rm AGN}$ [erg s$^{-1}$]",
               NH[on], NHI[on], T[on], z,
               HERE / "fig21r_los_columns_vs_lbol.png")


# --- paper figure ----------------------------------------------------------
# Halo-mass bands. The raw lambda trend is confounded: median M_200 climbs
# from 10^10.81 to 10^11.40 across the plotted range, so a single pooled curve
# would show the mass trend and the accretion trend superposed. These three
# bands tile the lambda axis between them (each is drawn only where it holds
# at least MIN_PER_BIN halos) and carry the result at fixed mass.
PAPER_BANDS = (
    (10.5, 10.9, "#2c7fb8"),
    (10.9, 11.2, "#636363"),
    (11.2, 11.5, "#c1341c"),
)
MIN_PER_BIN = 40
BREAK_BAND = (0.035, 0.066)   # fitted f_esc rise of Figure 21c, same numbers


def paper_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        # Match the typography sizes in plot_band_resolved_escape.py (fig07p).
        "font.size": 12.41, "axes.labelsize": 13.46,
        "xtick.labelsize": 11.48, "ytick.labelsize": 11.48,
        "legend.fontsize": 10.43, "axes.linewidth": 1.05,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "legend.frameon": False, "lines.solid_capstyle": "round",
        "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def plot_paper():
    d = np.load(DATA / f"los_columns_vs_lambda_snap{SNAP:03d}.npz")
    lam, NH, NHI, T = d["lam"], d["NH"], d["NHI"], d["Tcol"]
    lm = np.log10(d["m200"])
    z = float(d["z"])
    lb = np.digitize(lam, LAM_EDGES) - 1
    xc = np.sqrt(LAM_EDGES[1:] * LAM_EDGES[:-1])

    paper_style()
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.65), sharex=True,
                             gridspec_kw={"height_ratios": (1.3, 1.0)})
    panels = ((((NH, "-"), (NHI, "--")), r"Column density $[{\rm cm^{-2}}]$"),
              (((T, "-"),), r"$\langle T\rangle_{\rm col}\ [{\rm K}]$"))
    for ax, (quantities, ylab) in zip(axes, panels):
        for q, linestyle in quantities:
            for lo, hi, col in PAPER_BANDS:
                sel = (lm >= lo) & (lm < hi)
                xs, med, p16, p84 = [], [], [], []
                for b in range(LAM_EDGES.size - 1):
                    v = q[sel & (lb == b)]
                    v = v[np.isfinite(v)]
                    if v.size < MIN_PER_BIN:
                        continue
                    a, m, c = np.percentile(v, [16, 50, 84])
                    xs.append(xc[b]), p16.append(a), med.append(m), p84.append(c)
                if len(xs) < 3:
                    continue
                ax.fill_between(xs, p16, p84, color=col, alpha=0.16, lw=0)
                ax.plot(xs, med, color=col, lw=2.0, ls=linestyle)
        ax.axvspan(*BREAK_BAND, color="0.88", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(ylab)
    mass_handles = [Line2D([], [], color=col, lw=2,
                           label=rf"$10^{{{lo}}}$--$10^{{{hi}}}$")
                    for lo, hi, col in PAPER_BANDS]
    mass_legend = axes[0].legend(handles=mass_handles, loc="lower left",
                                 bbox_to_anchor=(0.02, 0.0), ncol=1, frameon=False,
                                 borderaxespad=0.0,
                                 title=r"$M_{\rm halo}\,[{\rm M}_\odot]$", title_fontsize=10.43,
                                 handlelength=1.5, labelspacing=0.25)
    axes[0].add_artist(mass_legend)
    column_handles = [Line2D([], [], color="0.2", lw=2, ls=style, label=label)
                      for style, label in (("-", r"$N_{\rm H}$"), ("--", r"$N_{\rm HI}$"))]
    axes[0].legend(handles=column_handles, loc="center right",
                   bbox_to_anchor=(0.98, 0.52), frameon=False,
                   handlelength=1.5, labelspacing=0.25)
    axes[-1].set_xlabel(r"$\lambda_{\rm Edd}$")
    # The grey band is the fitted f_esc rise of Fig. 21c; name it once.
    axes[1].annotate(r"$f_{\rm esc}$ rise", xy=(np.sqrt(BREAK_BAND[0] * BREAK_BAND[1]), 0.06),
                     xycoords=("data", "axes fraction"), ha="center", va="bottom",
                     fontsize=7.6, color="0.35")
    fig.subplots_adjust(left=0.27, right=0.975, top=0.97, bottom=0.10, hspace=0.0)
    fig.align_ylabels(axes)
    out = HERE / "fig21r_los_columns"
    fig.savefig(f"{out}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(f"{out}.png", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    import shutil
    tf = Path("/home/yuanbian/project/LyC/text/fig")
    for ext in ("pdf", "png"):
        shutil.copy2(f"{out}.{ext}", tf / f"fig21r_los_columns.{ext}")
    print(f"[write] {out}.pdf  (z={z:.2f}, synced to text/fig)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--explore", action="store_true",
                    help="also render the exploratory vs-lambda / vs-Lbol pair")
    args = ap.parse_args()
    if not args.plot_only:
        measure()
    if args.explore:
        plot()
    plot_paper()
