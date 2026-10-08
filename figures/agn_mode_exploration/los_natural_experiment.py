#!/usr/bin/env python3
"""Within-halo test of the AGN association: follow one halo across a sequence
of snapshots and ask whether its neutral column responds when its own black
hole changes accretion state.

Everything in Section 4.1 so far compares different halos at one epoch. This
compares the SAME halo at several epochs, which controls halo identity,
stellar population and environment far better than any cross-sectional match.

Halo identity is SubhaloIDMostbound of the central subhalo, read from the
group catalogs via GroupFirstSub. This is the standard tag and it follows the
halo's own potential minimum.

Two earlier designs were tried and dropped. Tagging by the most massive black
hole's ParticleID looked cheap and safe, but it tracks the black hole rather
than the halo, and halos whose dominant BH changes identity in a merger drop
out silently. Those are exactly the halos most likely to have swung in
accretion rate, so the failure is a selection bias, not a safe failure. The
Gadget-4 halo merger tree in Lumina_combined_outputs is the principled
alternative and its GroupNr was verified to equal our gid exactly, but its
trees span files (trees.100.hdf5 lists 8242 trees in TreeTable against 8243
TreeIDs in TreeHalos, with StartOffset not the cumulative Length), so reading
it correctly means stitching across 942 files and ~1 TB to recover links the
group catalogs already carry.

Time sampling. Snapshots 117-120 are star+BH-only mini snapshots -- they
carry no PartType0 at all, which a first submission discovered at runtime
after a file-existence check had passed for them. Gas columns can therefore only be traced at the two full snapshots, 116 and
121 (GAS_EPOCHS below), and the mini snapshots are not used. The 1-12 Myr recombination time of the gas that carries
N_HI is far shorter than that 76 Myr baseline, so the two epochs are both
settled states; the response lag itself is not measurable with this output
cadence.

Design. Halos are selected on their lambda_Edd change between the first and
last snapshot: "movers" cross the fitted f_esc rise band (0.035-0.066),
"controls" are matched to them in halo mass, starting lambda, and SFR at
both gas epochs, but their lambda barely moves. The control set is not
optional. The sequence spans z = 5.00 to 4.75, so every quantity drifts, and
only the mover-minus-control difference isolates the part attributable to
the change in accretion state. The SFR matching at both ends is what closes
the last loophole of the cross-sectional analysis: an accretion episode that
coincides with a central starburst would otherwise let the young stars, not
the black hole, take credit for the ionization.

Usage:
  python los_natural_experiment.py --dry-run   # sample sizes only
  python los_natural_experiment.py             # measure + plot (SLURM)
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

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import los_column_vs_lambda as L  # noqa: E402

SNAPS = (116, 117, 118, 119, 120, 121)
# Gas exists only at the full snapshots. The mini snapshots in between are
# not read at all: their catalogs carry the unthrottled cut, and nothing
# downstream uses their lambda values, so loading them only re-imposed a
# selection this analysis deliberately drops.
GAS_EPOCHS = (0, 5)   # indices into SNAPS
GE = (0, 1)           # after build_chain(), metas/rows hold only these two
BREAK_BAND = (0.035, 0.066)
QUIET_DLOG = 0.05        # |dlog10 lambda| over the sequence defining a control
N_PER_GROUP = 1200       # cap on movers; controls are matched one-for-one
MASS_TOL = 0.05          # dex, control matching in log M200
LAM_TOL = 0.10           # dex, control matching in starting lambda
# Controls are also matched in log SFR at BOTH gas epochs. Matching only the
# starting SFR would leave the loophole this closes: an accretion episode
# that coincides with a central starburst, whose young stars ionize the same
# gas. Matching the SFR trajectory hands the controls the same stellar
# ionizing history and leaves the black hole as the only thing that differs.
SFR_TOL = 0.20           # dex, starting SFR (loosened to widen the pool)
DSFR_TOL = 0.06          # dex, change in log SFR between the gas epochs
SFR_FLOOR = 1e-3         # Msun/yr, floor before taking the log
N_PROC = 8
N_BLOCKS = 96
SEED = 4242

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def catalog(snap):
    d = L.SIMDIR
    return L.select_halos(d / f"fof_subhalo_tab_{snap:03d}.hdf5",
                          d / f"snap_{snap:03d}.hdf5")


def build_chain():
    """Halos present, in band and unthrottled at both GAS EPOCHS.

    Requiring that at every snapshot of SNAPS, as a first version did, cut
    the pool from 446k to 114k and the crossing samples by the same factor.
    It was there to support a response-lag measurement across the mini
    snapshots, which turned out to be impossible because they carry no gas,
    but the cut outlived the plan. Gas is only ever traced at the two full
    snapshots, so those are the only epochs at which the selection has to
    hold.
    """
    metas = [catalog(SNAPS[i]) for i in GAS_EPOCHS]
    common = None
    for i in GE:
        h = metas[i]["haloid"]
        h = h[h > 0]
        common = h if common is None else np.intersect1d(common, h)
    log(f"{common.size:,} halos unthrottled at both gas epochs")
    # Row of each surviving halo within each gas epoch's catalog. Only the
    # gas epochs are indexed: nothing downstream reads a mini snapshot, and
    # their catalogs carry the unthrottled cut, so intersecting with them
    # would silently re-impose the very condition this selection drops.
    rows = []
    for i in GE:
        m = metas[i]
        order = np.argsort(m["haloid"])
        pos = order[np.searchsorted(m["haloid"], common, sorter=order)]
        assert np.array_equal(m["haloid"][pos], common)
        rows.append(pos)
    rows = np.stack(rows)                       # (2, n_halo)
    lam = np.stack([m["lam"][r] for m, r in zip(metas, rows)])
    lm = np.log10(np.stack([m["m200"][m["gids"][r]]
                            for m, r in zip(metas, rows)]))
    # log SFR with a floor, so quiescent halos match one another rather
    # than producing -inf.
    lsfr = np.log10(np.maximum(np.stack([m["sfr"][r] for m, r in zip(metas, rows)]),
                               SFR_FLOOR))
    dlog = np.log10(lam[-1]) - np.log10(lam[0])
    up = (lam[0] < BREAK_BAND[0]) & (lam[-1] > BREAK_BAND[1])
    dn = (lam[0] > BREAK_BAND[1]) & (lam[-1] < BREAK_BAND[0])
    quiet = np.abs(dlog) < QUIET_DLOG
    log(f"  up-crossers {int(up.sum()):,}  down-crossers {int(dn.sum()):,}  "
        f"quiet {int(quiet.sum()):,}")
    log(f"  M200 growth over the sequence: median "
        f"{10**np.median(lm[-1] - lm[0]):.3f}x")
    return dict(metas=metas, rows=rows, lam=lam, lm=lm, lsfr=lsfr, dlog=dlog,
                up=up, dn=dn, quiet=quiet, haloid=common)


def pick_controls(P, movers, rng):
    """One quiet halo per mover, matched in log M200 and starting lambda."""
    qi = np.nonzero(P["quiet"])[0]
    if qi.size == 0:
        return np.array([], dtype=int)
    g0, g1 = GE
    # Match the SFR CHANGE directly, tightly, rather than each endpoint
    # loosely. Endpoint matching at 0.15 dex each left the control pool's
    # median dlogSFR 0.14 dex below the up-crossers' (quiet halos with a
    # rising SFR are rare), and that residual starburst accounted for
    # ~0.23 of the 0.51 dex N_HI difference by within-group regression.
    feat = lambda idx: np.stack([P["lm"][0][idx],  # noqa: E731
                                 np.log10(P["lam"][0][idx]),
                                 P["lsfr"][g0][idx],
                                 P["lsfr"][g1][idx] - P["lsfr"][g0][idx]], axis=-1)
    tol = np.array([MASS_TOL, LAM_TOL, SFR_TOL, DSFR_TOL])
    key = feat(qi)
    pairs, used, unmatched = [], np.zeros(qi.size, bool), 0
    for m in np.nonzero(movers)[0]:
        d = np.abs(key - feat(m))
        cand = np.nonzero((d < tol).all(axis=1) & ~used)[0]
        if cand.size == 0:
            unmatched += 1
            continue
        j = cand[rng.integers(cand.size)]
        used[j] = True
        pairs.append((m, qi[j]))
    log(f"controls: {len(pairs)} matched in M200, starting lambda, starting SFR "
        f"and dlogSFR (tol {DSFR_TOL}); {unmatched} movers found no control")
    # (mover, control) pairs. The pairing is what the analysis runs on: the
    # up- and down-crossers have opposite dlogSFR, so a pooled control median
    # is the right baseline for neither, and a first version that subtracted
    # it inflated the down-crossers' N_HI recovery from +0.35 to +0.73 dex.
    return np.array(pairs, dtype=int).reshape(-1, 2)


_W = {}
_P = {}


def _init():
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    g = L.build_bpass_tables()
    _W["ndot"] = (g[0], g[1], g[3])
    # One snapshot open at a time. Holding all six open and walking a halo
    # through them, as the first version did, made every halo issue reads to
    # six files in turn and destroyed the read locality the offset ordering
    # exists to create: it managed under 12 of 96 blocks in 3h39m, on track
    # for 29h against a 12h wall, where the single-snapshot fig21r run does
    # 0.27 s/halo. The outer loop over snapshots below is what fixes it.
    _W["f"] = None
    _W["snap"] = None


def _open(i):
    if _W["snap"] == i:
        return _W["p0"], _W["p4"]
    if _W["f"] is not None:
        _W["f"].close()
    # i indexes GE (0, 1), not SNAPS: after build_chain() everything is in
    # gas-epoch space, and SNAPS[1] is a mini snapshot with no gas at all.
    f = h5py.File(L.SIMDIR / f"snap_{SNAPS[GAS_EPOCHS[i]]:03d}.hdf5", "r")
    _W["f"], _W["snap"] = f, i
    _W["p0"], _W["p4"] = f["PartType0"], f["PartType4"]
    return _W["p0"], _W["p4"]


def _work(job):
    """Trace one block of halos at ONE snapshot, in that file's offset order."""
    i, idxs, seed = job
    rng = np.random.default_rng(seed)
    p0, p4 = _open(i)
    meta, rows = _P["metas"][i], _P["rows"][i]
    order = idxs[np.argsort(meta["offt"][meta["gids"][rows[idxs]], 0])]
    out = []
    for k in order:
        g = int(meta["gids"][rows[k]])
        r = L.trace_halo(p0, p4, meta, g, _W["ndot"], rng)
        if r is not None:
            out.append((int(k), r[0], r[1], r[2]))
    return i, out


def measure():
    rng = np.random.default_rng(SEED)
    P = build_chain()
    global _P
    _P = P

    mi = np.nonzero(P["up"] | P["dn"])[0]
    if mi.size > N_PER_GROUP:
        mi = rng.choice(mi, N_PER_GROUP, replace=False)
    mv = np.zeros(P["up"].size, bool)
    mv[mi] = True
    pairs = pick_controls(P, mv, rng)
    ci = pairs[:, 1]
    log(f"tracing {mi.size:,} movers and {ci.size:,} controls "
        f"at {len(GE)} gas epochs each")

    sel = np.concatenate([mi, ci])
    # Jobs are (gas epoch, block): the snapshot index is the outer key so a
    # worker stays on one file for a whole block, and only the full
    # snapshots are traced -- the mini snapshots have no gas.
    parts = [b for b in np.array_split(sel, N_BLOCKS) if b.size]
    jobs = [(i, b, SEED + 1 + i * len(parts) + j)
            for i in GE for j, b in enumerate(parts)]
    gcol = {i: c for c, i in enumerate(GE)}

    # (halo, gas epoch, [NH, NHI, T]); NaN marks a halo that failed to trace
    # at that epoch, and any halo with a NaN anywhere is dropped at the end
    # so every surviving row is the same object at both ends.
    pos = {int(k): j for j, k in enumerate(sel)}
    q = np.full((sel.size, len(GE), 3), np.nan)
    done = 0
    with mp.get_context("fork").Pool(N_PROC, initializer=_init) as pool:
        for i, out in pool.imap_unordered(_work, jobs):
            for k, nh, nhi, t in out:
                q[pos[k], gcol[i]] = (nh, nhi, t)
            done += 1
            if done % 24 == 0:
                log(f"  job {done}/{len(jobs)} "
                    f"({100 * np.isfinite(q[:, :, 0]).mean():.0f}% of cells filled)")
    keep = np.isfinite(q).all(axis=(1, 2))
    k = sel[keep]
    q = q[keep]
    log(f"{int(keep.sum()):,} of {sel.size:,} halos traced at both epochs")
    out = DATA / "los_natexp_chain.npz"
    np.savez(out, k=k, NH=q[:, :, 0], NHI=q[:, :, 1], T=q[:, :, 2],
             lam=P["lam"][:, k].T, lm=P["lm"][:, k].T, lsfr=P["lsfr"][:, k].T,
             is_up=P["up"][k], is_dn=P["dn"][k], is_quiet=P["quiet"][k],
             pairs=pairs,       # (mover, control) as chain indices, same space as k
             snaps=np.array(SNAPS), gas_snaps=np.array([SNAPS[i] for i in GAS_EPOCHS]),
             z_gas=np.array([m["z"] for m in P["metas"]]))
    log(f"saved {out}  ({len(k)} halos)")


def report_and_plot():
    d = np.load(DATA / "los_natexp_chain.npz")
    zg = d["z_gas"]
    lg = lambda x: np.log10(np.maximum(x, 1e-30))  # noqa: E731
    groups = (("up-crossers", d["is_up"], "#c1341c"),
              ("down-crossers", d["is_dn"], "#2c7fb8"),
              ("controls", d["is_quiet"], "0.45"))
    # Within-halo change between the two full snapshots. The neutral FRACTION
    # of the traversed column, not N_HI itself, is the ionization diagnostic:
    # N_HI mixes how much gas the sightline crosses with how ionized it is,
    # and the gas supply is not constant here (N_H rises with lambda). With
    # the fraction the three panels map one to one onto the three candidate
    # mechanisms -- N_H for evacuation, N_HI/N_H for ionization, <T> for
    # heating -- and N_HI itself is still recoverable as the sum of the
    # first two.
    delta = {k: lg(d[k])[:, 1] - lg(d[k])[:, 0] for k in ("NH", "NHI", "T")}
    delta["fHI"] = delta["NHI"] - delta["NH"]

    print(f"\ngas epochs z = {zg[0]:.3f} -> {zg[1]:.3f}\n")
    # Matching check: the three groups should agree in M200 and in SFR at
    # both gas epochs, and differ only in what lambda does.
    g0, g1 = GE
    print(f"{'group':16s} {'N':>5} | {'logM200':>8} {'logSFR0':>8} {'logSFR1':>8} "
          f"{'dlogSFR':>8} | {'loglam0':>8} {'loglam1':>8}")
    for name, m, _ in groups:
        if m.sum() < 10:
            continue
        print(f"{name:16s} {int(m.sum()):5d} | {np.median(d['lm'][m, 0]):8.3f} "
              f"{np.median(d['lsfr'][m, g0]):8.3f} {np.median(d['lsfr'][m, g1]):8.3f} "
              f"{np.median(d['lsfr'][m, g1] - d['lsfr'][m, g0]):+8.3f} | "
              f"{np.median(np.log10(d['lam'][m, 0])):8.3f} "
              f"{np.median(np.log10(d['lam'][m, -1])):8.3f}")
    print()
    print(f"{'group':16s} {'N':>5} | {'dlogNH':>8} {'dlogNHI':>9} {'dlogT':>8}")
    for name, m, _ in groups:
        if m.sum() < 10:
            print(f"{name:16s} {int(m.sum()):5d} |  (too few)")
            continue
        s = [np.nanmedian(delta[k][m]) for k in ("NH", "NHI", "T")]
        print(f"{name:16s} {int(m.sum()):5d} | {s[0]:8.3f} {s[1]:9.3f} {s[2]:8.3f}")

    # Paired analysis: mover minus ITS OWN control, so each group carries the
    # baseline of controls matched to it. Pairs whose halos did not both
    # survive tracing are dropped.
    row = {int(kk): j for j, kk in enumerate(d["k"])}
    pr = np.array([(row[a], row[b]) for a, b in d["pairs"]
                   if int(a) in row and int(b) in row]).reshape(-1, 2)
    rng = np.random.default_rng(0)
    paired = {}
    print("\nPAIRED mover - own control (median of per-pair differences; "
          "bootstrap 16-84%):")
    for name, m, _ in groups[:2]:
        sel_p = pr[m[pr[:, 0]]]
        if sel_p.shape[0] < 10:
            print(f"  {name}: too few pairs ({sel_p.shape[0]})")
            continue
        res = {}
        for k in ("NH", "NHI", "fHI", "T"):
            diff = delta[k][sel_p[:, 0]] - delta[k][sel_p[:, 1]]
            diff = diff[np.isfinite(diff)]
            boot = np.array([np.median(rng.choice(diff, diff.size))
                             for _ in range(4000)])
            res[k] = (float(np.median(diff)), *np.percentile(boot, [16, 84]))
        paired[name] = (sel_p, res)
        dsfr_res = np.median(d["lsfr"][sel_p[:, 0], -1] - d["lsfr"][sel_p[:, 0], 0]
                             - (d["lsfr"][sel_p[:, 1], -1] - d["lsfr"][sel_p[:, 1], 0]))
        print(f"  {name} (N={sel_p.shape[0]}, residual dlogSFR {dsfr_res:+.3f}):")
        for k in ("NH", "NHI", "fHI", "T"):
            v, lo, hi = res[k]
            print(f"     dlog {k:4s} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # Main-text presentation: show the paired mover-minus-control distributions.
    # The median uncertainty is tiny compared with the halo-to-halo width, so
    # plotting bootstrap error bars hides the real scatter the reader needs to
    # see.
    L.paper_style()
    keys = ("NH", "fHI", "NHI", "T")
    titles = (r"$N_{\rm H}$",
              r"$N_{\rm HI}/N_{\rm H}$",
              r"$N_{\rm HI}$",
              r"$\langle T\rangle_{\rm col}$")
    xmin, xmax = -4.0, 3.0
    groups_main = (("up-crossers", r"$\lambda_{\rm Edd}$ Rising", "#c1341c"),
                   ("down-crossers", r"$\lambda_{\rm Edd}$ Falling", "#2c7fb8"))
    label_size = plt.rcParams["axes.labelsize"]
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 2.65), sharex=True,
                             gridspec_kw=dict(left=0.17, right=0.995,
                                              bottom=0.155, top=0.995,
                                              wspace=0.04, hspace=0.04))
    for ax, k, title in zip(axes.flat, keys, titles):
        bins = np.linspace(xmin, xmax, 38)
        for name, lab, col in groups_main:
            if name not in paired:
                continue
            sel_p, res = paired[name]
            diff = delta[k][sel_p[:, 0]] - delta[k][sel_p[:, 1]]
            diff = diff[np.isfinite(diff)]
            ax.hist(diff, bins=bins, density=True, histtype="stepfilled",
                    color=col, alpha=0.28, label=rf"{lab} ($N={diff.size}$)")
            ax.hist(diff, bins=bins, density=True, histtype="step",
                    color=col, lw=1.2)
            ax.axvline(res[k][0], color=col, lw=1.4)
        ax.axvline(0.0, color="0.70", lw=0.8, zorder=0)
        ax.set_xlim(xmin, xmax)
        ax.text(0.04, 0.92, title, transform=ax.transAxes,
                ha="left", va="top", fontsize=label_size)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    for ax in axes[0, :]:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    fig.text(0.58, 0.060, "Paired Offset From Control [dex]",
             ha="center", va="center", fontsize=label_size)
    fig.text(0.055, 0.56, "Probability Density",
             ha="center", va="center", rotation=90, fontsize=label_size)
    out = HERE / "fig21s_natural_experiment"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=300)

    import shutil
    tf = Path("/home/yuanbian/project/LyC/text/fig")
    for ext in ("pdf", "png"):
        shutil.copy2(f"{out}.{ext}", tf / f"{out.name}.{ext}")
    print(f"\n[write] {out}.pdf  (synced to text/fig)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        build_chain()
    else:
        if not args.plot_only:
            measure()
        report_and_plot()
