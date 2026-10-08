#!/usr/bin/env python3
"""Continuous within-halo response: how the traversed columns change when a
halo's own black hole changes accretion rate, using every halo rather than
only those crossing a threshold.

This supersedes the binary design of los_natural_experiment.py, which sorted
halos into "crossed the f_esc break upward", "crossed downward" and "stayed
put" and compared matched groups. That inherited the break framing of
Figure 21c and threw away almost every halo: of 200,102 halos unthrottled at
both epochs, only 1,808 cross the band in either direction. Worse, it
presupposes the threshold it should be testing.

Here every sampled halo contributes a point, and the question becomes a
regression:

    dlog (N_HI/N_H) ~ a * dlog lambda_Edd + b * dlog SFR + c * dlog M200

over the interval z = 5.00 -> 4.75 (76 Myr). Matching is replaced by
covariates, which uses the whole sample instead of discarding halos that
find no partner, and the shape of the response in dlog lambda can be read
off directly rather than assumed to be a step.

Every eligible halo (~200k, unthrottled at both epochs) is traced -- no
stratified subsampling. The DLAM_EDGES/stratify() machinery is kept only
for its per-stratum log line and because it still assigns a weight to each
halo (=1 when nothing is capped), so measure() and report_and_plot() did
not need to change shape.

Cost is ray tracing: ~2.5 s per halo-epoch on the current N_RAYS. Tracing
everything is ~2.5 s * 400k halo-epochs / N_PROC; at N_PROC=48 that is
~5.8 h, run on sched_mit_mvogelsb (up to 14 d) rather than mit_normal
(12 h cap) for headroom.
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
import los_natural_experiment as NE  # noqa: E402

GAS_SNAPS = (116, 121)
# Strata in dlog10 lambda_Edd. Edges are wide in the tails where halos are
# scarce and narrow in the core where they are not. Kept only so the
# stratum-by-stratum log line still prints; PER_STRATUM below is set high
# enough that nothing is actually capped -- every eligible halo is traced.
DLAM_EDGES = np.array([-3.0, -0.6, -0.4, -0.3, -0.2, -0.1, -0.05,
                       0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 3.0])
PER_STRATUM = 10**9      # no cap: trace the full ~200k-halo pool
N_PROC = 48
N_BLOCKS = 512
SEED = 7777

t0 = time.time()


def log(m):
    print(f"[{time.time()-t0:7.1f}s] {m}", flush=True)


def build_pairs():
    metas = [L.select_halos(L.SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5",
                            L.SIMDIR / f"snap_{s:03d}.hdf5") for s in GAS_SNAPS]
    common = None
    for m in metas:
        h = m["haloid"][m["haloid"] > 0]
        common = h if common is None else np.intersect1d(common, h)
    rows = []
    for m in metas:
        order = np.argsort(m["haloid"])
        pos = order[np.searchsorted(m["haloid"], common, sorter=order)]
        assert np.array_equal(m["haloid"][pos], common)
        rows.append(pos)
    rows = np.stack(rows)
    lam = np.stack([m["lam"][r] for m, r in zip(metas, rows)])
    lm = np.log10(np.stack([m["m200"][m["gids"][r]] for m, r in zip(metas, rows)]))
    lsfr = np.log10(np.maximum(
        np.stack([m["sfr"][r] for m, r in zip(metas, rows)]), NE.SFR_FLOOR))
    dlam = np.log10(lam[1]) - np.log10(lam[0])
    log(f"{common.size:,} halos unthrottled at both epochs; "
        f"dlog lambda 5/50/95% = "
        + "/".join(f"{v:+.2f}" for v in np.percentile(dlam, [5, 50, 95])))
    return dict(metas=metas, rows=rows, lam=lam, lm=lm, lsfr=lsfr, dlam=dlam)


def stratify(dlam, rng):
    """Sample within strata of dlog lambda; return indices and their weights."""
    b = np.digitize(dlam, DLAM_EDGES) - 1
    idx, wt = [], []
    for k in range(DLAM_EDGES.size - 1):
        pool = np.nonzero(b == k)[0]
        if pool.size == 0:
            continue
        take = pool if pool.size <= PER_STRATUM else rng.choice(
            pool, PER_STRATUM, replace=False)
        idx.append(take)
        # Each sampled halo stands for pool.size / take.size of the population.
        wt.append(np.full(take.size, pool.size / take.size))
        log(f"  stratum {DLAM_EDGES[k]:+.2f}..{DLAM_EDGES[k+1]:+.2f}: "
            f"{pool.size:,} available, {take.size:,} traced")
    return np.concatenate(idx), np.concatenate(wt)


_W, _P = {}, {}


def _init():
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    g = L.build_bpass_tables()
    _W["ndot"] = (g[0], g[1], g[3])
    _W["f"] = _W["snap"] = None


def _open(i):
    if _W["snap"] != i:
        if _W["f"] is not None:
            _W["f"].close()
        f = h5py.File(L.SIMDIR / f"snap_{GAS_SNAPS[i]:03d}.hdf5", "r")
        _W["f"], _W["snap"] = f, i
        _W["p0"], _W["p4"] = f["PartType0"], f["PartType4"]
    return _W["p0"], _W["p4"]


def _work(job):
    i, idxs, seed = job
    rng = np.random.default_rng(seed)
    p0, p4 = _open(i)
    meta, rows = _P["metas"][i], _P["rows"][i]
    order = idxs[np.argsort(meta["offt"][meta["gids"][rows[idxs]], 0])]
    out = []
    for k in order:
        r = L.trace_halo(p0, p4, meta, int(meta["gids"][rows[k]]),
                         _W["ndot"], rng)
        if r is not None:
            out.append((int(k), r[0], r[1], r[2]))
    return i, out


def measure():
    global _P
    rng = np.random.default_rng(SEED)
    P = build_pairs()
    _P = P
    sel, wt = stratify(P["dlam"], rng)
    log(f"tracing {sel.size:,} halos at 2 epochs")

    parts = [b for b in np.array_split(sel, N_BLOCKS) if b.size]
    jobs = [(i, b, SEED + 1 + i * len(parts) + j)
            for i in (0, 1) for j, b in enumerate(parts)]
    pos = {int(k): j for j, k in enumerate(sel)}
    q = np.full((sel.size, 2, 3), np.nan)
    done = 0
    with mp.get_context("fork").Pool(N_PROC, initializer=_init) as pool:
        for i, out in pool.imap_unordered(_work, jobs):
            for k, nh, nhi, t in out:
                q[pos[k], i] = (nh, nhi, t)
            done += 1
            if done % 32 == 0:
                log(f"  job {done}/{len(jobs)} "
                    f"({100 * np.isfinite(q[:, :, 0]).mean():.0f}% filled)")
    keep = np.isfinite(q).all(axis=(1, 2))
    out = DATA / "los_response_continuous.npz"
    np.savez(out, k=sel[keep], w=wt[keep],
             NH=q[keep, :, 0], NHI=q[keep, :, 1], T=q[keep, :, 2],
             dlam=P["dlam"][sel[keep]],
             lam0=P["lam"][0][sel[keep]], lam1=P["lam"][1][sel[keep]],
             lm=P["lm"][:, sel[keep]].T, lsfr=P["lsfr"][:, sel[keep]].T,
             z_gas=np.array([m["z"] for m in P["metas"]]),
             gas_snaps=np.array(GAS_SNAPS))
    log(f"saved {out}  ({int(keep.sum()):,} halos)")


def report_and_plot(continuous_only=False):
    d = np.load(DATA / "los_response_continuous.npz")
    lg = lambda x: np.log10(np.maximum(x, 1e-30))  # noqa: E731
    dNH = lg(d["NH"])[:, 1] - lg(d["NH"])[:, 0]
    dNHI = lg(d["NHI"])[:, 1] - lg(d["NHI"])[:, 0]
    dfHI = dNHI - dNH
    dT = lg(d["T"])[:, 1] - lg(d["T"])[:, 0]
    dlam = d["dlam"]
    dsfr = d["lsfr"][:, 1] - d["lsfr"][:, 0]
    dm = d["lm"][:, 1] - d["lm"][:, 0]
    w = d["w"]

    # Weighted least squares with dlogSFR and dlogM200 as covariates. The
    # coefficient on dlog lambda is the response the binary design estimated
    # from crossings alone.
    X = np.column_stack([np.ones_like(dlam), dlam, dsfr, dm])
    rng = np.random.default_rng(0)
    print(f"\nz = {d['z_gas'][0]:.3f} -> {d['z_gas'][1]:.3f}; "
          f"{dlam.size:,} halos\n")
    print(f"{'response':22s} {'d/dlog lambda':>14} {'d/dlogSFR':>11} "
          f"{'d/dlogM200':>11}")
    fits = {}
    if not continuous_only:
        for name, y in ((r"dlog N_H", dNH), (r"dlog (N_HI/N_H)", dfHI),
                        (r"dlog N_HI", dNHI), (r"dlog <T>", dT)):
            ok = np.isfinite(y)
            sw = np.sqrt(w[ok])
            beta, *_ = np.linalg.lstsq(X[ok] * sw[:, None], y[ok] * sw, rcond=None)
            boots = []
            for _ in range(400):
                s = rng.integers(0, ok.sum(), ok.sum())
                b2, *_ = np.linalg.lstsq((X[ok] * sw[:, None])[s],
                                         (y[ok] * sw)[s], rcond=None)
                boots.append(b2[1])
            lo, hi = np.percentile(boots, [16, 84])
            fits[name] = (beta, lo, hi)
            print(f"  {name:20s} {beta[1]:+8.3f} [{lo:+.3f},{hi:+.3f}] "
                  f"{beta[2]:+11.3f} {beta[3]:+11.3f}")

    # Every individual halo, plotted as-measured. No binning, no fit, no
    # covariate adjustment -- just the raw cloud of the full traced sample,
    # shown as a density because a plain scatter would be one solid blob.
    # Darker = more halos land there.
    import matplotlib.patheffects as pe
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogLocator, MaxNLocator
    L.paper_style()
    labs = (r"$\Delta \log N_{\rm H}$",
            r"$\Delta \log (N_{\rm HI} \,/\, N_{\rm H})$",
            r"$\Delta \log \langle T\rangle_{\rm col}$")
    medge = np.linspace(-0.9, 0.9, 19)
    mctr = 0.5 * (medge[1:] + medge[:-1])
    xlo, xhi = np.percentile(dlam[np.isfinite(dNH)], [0.5, 99.5])

    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.8), sharex=True,
                             gridspec_kw=dict(hspace=0.0, left=0.25,
                                              right=0.79, top=0.98,
                                              bottom=0.13))

    hbs = []
    for ax, y, lab in zip(axes, (dNH, dfHI, dT), labs):
        ok = np.isfinite(y)
        ylo, yhi = np.percentile(y[ok], [0.5, 99.5])
        hb = ax.hexbin(dlam[ok], y[ok], gridsize=42, cmap="Greys", mincnt=1,
                       extent=(xlo, xhi, ylo, yhi), linewidths=0.0)
        hbs.append(hb)
        # Running median: a plain visual guide through the cloud above, no
        # fit and no covariate adjustment, just tracing where the halos
        # pile up bin by bin so the eye doesn't have to average the cloud.
        b = np.digitize(dlam, medge) - 1
        mx, my = [], []
        for k in range(medge.size - 1):
            m = ok & (b == k)
            if m.sum() < 30:
                continue
            mx.append(mctr[k]); my.append(np.median(y[m]))
        ax.plot(mx, my, color="#c1341c", lw=1.8,
               path_effects=[pe.Stroke(linewidth=3.0, foreground="white"),
                             pe.Normal()], zorder=4)
        ax.axhline(0.0, color="0.55", lw=0.7, zorder=1)
        ax.axvline(0.0, color="0.55", lw=0.7, zorder=1)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel(lab, labelpad=3.0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[-1].set_xlabel(r"$\Delta \log \lambda_{\rm Edd}$")
    fig.align_ylabels(axes)

    # One shared color scale (log halo counts) across all three panels.
    vmax = max(hb.get_array().max() for hb in hbs)
    norm = LogNorm(vmin=1, vmax=vmax)
    for hb in hbs:
        hb.set_norm(norm)
    cax = fig.add_axes((0.81, 0.385, 0.023, 0.30))
    cb = fig.colorbar(hbs[0], cax=cax, ticks=LogLocator(base=10, numticks=5))
    cb.set_label("Halos / Bin", fontsize=plt.rcParams["axes.labelsize"], labelpad=3.0)
    cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"], pad=2.0)
    out = HERE / "fig21t_continuous_response"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=300)
    plt.close(fig)
    if continuous_only:
        import shutil
        tf = L.HERE.parents[1] / "text" / "fig"
        for ext in ("pdf", "png"):
            shutil.copy2(f"{out}.{ext}", tf / f"{out.name}.{ext}")
        print(f"\n[write] {out}.pdf  (synced to text/fig)", flush=True)
        return
    # Appendix diagnostic for the full traced common-halo sample. The right
    # panel is a partial-residual view: it subtracts the fitted intercept,
    # dlogSFR term, and dlogM200 term from dlog N_HI, leaving the dlog-lambda
    # dependence and residual scatter visible.
    beta_nhi, lo_nhi, hi_nhi = fits[r"dlog N_HI"]
    partial_nhi = dNHI - (beta_nhi[0] + beta_nhi[2] * dsfr + beta_nhi[3] * dm)
    diag = ((dNHI, r"$\Delta \log N_{\rm HI}$"),
            (partial_nhi, r"$\Delta \log N_{\rm HI}$ partial residual"))
    fig2, axes2 = plt.subplots(1, 2, figsize=(7.2, 2.95), sharex=True,
                               gridspec_kw=dict(wspace=0.32, left=0.09,
                                                right=0.88, top=0.92,
                                                bottom=0.18))
    hbs2 = []
    full_xlo = float(np.nanmin(dlam))
    full_xhi = float(np.nanmax(dlam))
    xpad = 0.02 * (full_xhi - full_xlo)
    diag_edges = np.linspace(full_xlo, full_xhi, 31)
    diag_ctr = 0.5 * (diag_edges[1:] + diag_edges[:-1])
    for ax, (y, ylab) in zip(axes2, diag):
        ok = np.isfinite(dlam) & np.isfinite(y)
        ylo, yhi = np.percentile(y[ok], [0.1, 99.9])
        hb = ax.hexbin(dlam[ok], y[ok], gridsize=58, cmap="Greys",
                       mincnt=1, linewidths=0.0)
        hbs2.append(hb)
        b = np.digitize(dlam, diag_edges) - 1
        mx, my = [], []
        for k in range(diag_edges.size - 1):
            m = ok & (b == k)
            if m.sum() < 100:
                continue
            mx.append(diag_ctr[k])
            my.append(np.median(y[m]))
        ax.plot(mx, my, color="#c1341c", lw=1.8,
                path_effects=[pe.Stroke(linewidth=3.0, foreground="white"),
                              pe.Normal()], zorder=4)
        ax.axhline(0.0, color="0.55", lw=0.7, zorder=1)
        ax.axvline(0.0, color="0.55", lw=0.7, zorder=1)
        ax.set_xlim(full_xlo - xpad, full_xhi + xpad)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel(r"$\Delta \log \lambda_{\rm Edd}$")
        ax.set_ylabel(ylab, fontsize=8.2)
    axes2[1].annotate(rf"$\partial/\partial\Delta\log\lambda_{{\rm Edd}}="
                      rf"{beta_nhi[1]:+.2f}^{{+{hi_nhi-beta_nhi[1]:.2f}}}"
                      rf"_{{-{beta_nhi[1]-lo_nhi:.2f}}}$",
                      (0.05, 0.95), xycoords="axes fraction", ha="left",
                      va="top", fontsize=7.4, color="0.25")
    vmax2 = max(hb.get_array().max() for hb in hbs2)
    norm2 = LogNorm(vmin=1, vmax=vmax2)
    for hb in hbs2:
        hb.set_norm(norm2)
    cb2 = fig2.colorbar(hbs2[0], ax=axes2, shrink=0.76, aspect=22, pad=0.02)
    cb2.set_label("halos / hex", fontsize=8.0)
    cb2.ax.tick_params(labelsize=7.0)
    out2 = HERE / "fig21t_full_nhi_response"
    fig2.savefig(f"{out2}.pdf")
    fig2.savefig(f"{out2}.png", dpi=300)

    import shutil
    tf = Path("/home/yuanbian/project/LyC/text/fig")
    for stem in (out, out2):
        for ext in ("pdf", "png"):
            shutil.copy2(f"{stem}.{ext}", tf / f"{stem.name}.{ext}")
    print(f"\n[write] {out}.pdf and {out2}.pdf  (synced to text/fig)",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--continuous-only", action="store_true",
                    help="redraw only the continuous-response figure from the existing LOS cache")
    args = ap.parse_args()
    if args.dry_run:
        P = build_pairs()
        stratify(P["dlam"], np.random.default_rng(SEED))
    else:
        if not args.plot_only and not args.continuous_only:
            measure()
        report_and_plot(continuous_only=args.continuous_only)
