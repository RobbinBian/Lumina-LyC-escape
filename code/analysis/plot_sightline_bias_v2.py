#!/usr/bin/env python3
"""Single-sightline LyC measurements: fidelity, and the bias a flux-limited
survey inherits from it, with and without dust.

Top and middle panels: P(f_esc^LOS | f_esc^4pi), pooled over every snapshot that has
escape maps. Both panels put the DUSTY run's f_esc^4pi on x, so a column holds
the same halos in each and the two can be read against one another. With each
panel on its own variant's f_esc^4pi they could not be, and the dust-free
f_esc^4pi is useless as the shared axis because it saturates: almost every
mapped halo sits against the ceiling, leaving no low end to resolve.

So the top panel keeps this figure's original question, how far one sightline
strays from its own all-sky mean, while the middle panel becomes a cross-variant
comparison, what the same halo would leak with the dust taken out.

Lower panel: what a survey reports. A galaxy enters a flux-limited sample when
the LyC luminosity along our sightline clears the limit, so sightlines pointing
down an open channel are preferentially selected. The gap between the two
curves of a pair is the sightline bias; the offset of the lower curve from
unity is the selection bias, which runs the other way because a bright limit
picks massive, dustier, less transparent galaxies.

Escape fractions here are totals, f_esc^ISM * f_esc^resolved, the quantity LyC
surveys report.

Usage: python plot_sightline_bias_v2.py
"""
from __future__ import annotations

import argparse
import shutil
import sys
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
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE = (ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
         / "fig16_sightline_bias_v2_measure.npz")
TEXT_FIG_DIR = ROOT / "text" / "fig"
# 2026-08-28: 066 (z=8.0) added, matching plot_sightline_bias.py. It carries
# maps for 426 halos. Free to include here because the ratio switch forces a
# full cache rebuild anyway.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
N_MIN_CURVE = 1            # curves run wherever a column holds anything
ROW_CHUNK = 4096

# Axes carry the total escape fraction, f_esc^ISM * f_esc^resolved, so they can
# be read against measured escape fractions directly. Section 2.4 declares
# f_esc^LOS and f_esc^4pi to be resolved quantities, so the caption has to say
# that this figure folds in the constant, which is what the escape clause there
# ("unless a figure or number is explicitly labeled otherwise") is for. The
# factor sets only where the axes sit: it leaves the conditional distribution's
# shape and every ratio in the right panel untouched.
F_ISM = 0.18
# Linear edges on linear axes. These were log-spaced while the panels were
# log-scaled; left log-spaced under linear axes the cells would widen steadily
# to the right, which reads as structure that is not in the data.
# 2026-08-28: x is the DUSTY run's f_esc^4pi in both panels, total units like
# y, so it spans the same 0 to F_ISM range the y axis does and nothing can
# fall off an edge. A dust/dust-free ratio was tried here first and reverted:
# the dust-free denominator barely moves (its column mean spans 1.24x against
# the dusty numerator's 3.4x), so the ratio was mostly a relabelled dusty
# f_esc^4pi, and it left the left panel's x built out of its own y.
# Binned over the full range on purpose, with the displayed window set
# separately by PLOT_XMIN: the histogram is what costs the map reads, and
# tying the panel's left edge to it would make every future "start the axis a
# bit further right" a full cache rebuild.
X_EDGES = np.linspace(0.0, F_ISM, 37)
PLOT_XMIN = 0.0
Y_EDGES = np.linspace(0.0, 1.05 * F_ISM, 46)
LIMITS = np.logspace(52.0, 56.5, 46)

# Sentence case, matching the "With dust" wording fig08c/fig21c already use.
VARIANTS = (("dtm", "With dust"), ("dustfree", "Dust-free"))
# Shared x label for the two joint panels. Named as the dusty run's quantity
# because that is what it is in BOTH panels, including the dust-free one.
# Symbols in math, words in ordinary text, so the words match the font the
# in-panel titles use.
XAXIS_LABEL = r"$f_{\rm esc}^{4\pi}$ (With dust)"


def setup_style() -> None:
    # Use larger type for the standalone stacked figure.
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 18.0, "axes.labelsize": 19.5,
        "xtick.labelsize": 16.5, "ytick.labelsize": 16.5,
        "legend.fontsize": 15.0, "axes.linewidth": 1.1,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "legend.frameon": False,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "savefig.dpi": 320, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


LW_MAIN = 2.75      # fig01c's data lines, used in the ratio panel
LW_MED = 1.6        # median in the joint panels
LW_PCT = 1.1        # percentile pair, subordinate to the median
LW_EQ = 1.2         # y = x reference


def save_cache(res: dict) -> None:
    """Persist the measurement so a cosmetic edit does not reread every map."""
    out = {"X_EDGES": X_EDGES, "Y_EDGES": Y_EDGES, "LIMITS": LIMITS,
           "F_ISM": np.array(F_ISM), "SNAPS": np.array(SNAPS)}
    for v, d in res.items():
        for k in ("joint", "halos_per_x", "n_det", "rep", "true", "frac"):
            out[f"{v}__{k}"] = np.asarray(d[k])
        out[f"{v}__parent"] = np.array(d["parent"])
        out[f"{v}__n_parent"] = np.array(d["n_parent"])
        out[f"{v}__snaps"] = np.array(sorted(d["per_snap"]))
        for snap, e in d["per_snap"].items():
            for k in ("n_det", "rep", "true", "frac"):
                out[f"{v}__s{snap:03d}__{k}"] = np.asarray(e[k])
            out[f"{v}__s{snap:03d}__z"] = np.array(e["z"])
            out[f"{v}__s{snap:03d}__n"] = np.array(e["n"])
            out[f"{v}__s{snap:03d}__parent"] = np.array(e["parent"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print(f"[cache] wrote {CACHE}", flush=True)


def load_cache() -> dict | None:
    """Return the cached measurement, or None if it does not match this setup.

    The binning, the flux limits, the ISM factor and the snapshot list all
    change the numbers, so all four are stored and checked. A cache that
    silently outlived its parameters would be far worse than a slow rebuild.
    """
    if not CACHE.exists():
        return None
    with np.load(CACHE) as c:
        for name, want in (("X_EDGES", X_EDGES), ("Y_EDGES", Y_EDGES),
                           ("LIMITS", LIMITS), ("SNAPS", np.array(SNAPS))):
            if name not in c or c[name].shape != np.shape(want) or \
                    not np.allclose(c[name], want):
                print(f"[cache] stale: {name} changed, rebuilding", flush=True)
                return None
        if not np.isclose(float(c["F_ISM"]), F_ISM):
            print("[cache] stale: F_ISM changed, rebuilding", flush=True)
            return None
        res = {}
        for v, _ in VARIANTS:
            if f"{v}__joint" not in c:
                print(f"[cache] stale: {v} missing, rebuilding", flush=True)
                return None
            d = {k: c[f"{v}__{k}"] for k in
                 ("joint", "halos_per_x", "n_det", "rep", "true", "frac")}
            d["parent"] = float(c[f"{v}__parent"])
            d["n_parent"] = int(c[f"{v}__n_parent"])
            d["per_snap"] = {}
            for snap in c[f"{v}__snaps"]:
                snap = int(snap)
                e = {k: c[f"{v}__s{snap:03d}__{k}"] for k in
                     ("n_det", "rep", "true", "frac")}
                e["z"] = float(c[f"{v}__s{snap:03d}__z"])
                e["n"] = int(c[f"{v}__s{snap:03d}__n"])
                e["parent"] = float(c[f"{v}__s{snap:03d}__parent"])
                d["per_snap"][snap] = e
            res[v] = d
    print(f"[cache] reusing {CACHE}", flush=True)
    return res


def sky_mean(snap: int, variant: str):
    """Sky-averaged f_esc per mapped halo, with the gids it belongs to.

    Returned WITHOUT the F_ISM factor: this only ever feeds the dust ratio,
    where the constant cancels.
    """
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as h:
        if "map" not in h or h["map"].shape[0] == 0:
            return None
        n = h["map"].shape[0]
        mgid = np.asarray(h["massive_gid"])[:n]
        out = np.empty(n, dtype=np.float64)
        for a in range(0, n, ROW_CHUNK):
            b = min(a + ROW_CHUNK, n)
            m = np.clip(np.asarray(h["map"][a:b], dtype=np.float32), 0.0, None)
            out[a:b] = m.mean(axis=1, dtype=np.float64)
    return mgid, out


def dtm_reference() -> dict:
    """The dusty run's f_esc^4pi per halo, keyed by snapshot.

    Both panels' x. Its own pass over the maps, because measure() walks one
    variant at a time and the DUST-FREE panel's x has to come from the other
    run. Keyed by massive_gid rather than by row order: the two variants
    happen to agree row for row everywhere checked, but nothing enforces that,
    and a silent misalignment would pair each halo with a stranger's opacity.

    Carries the F_ISM factor, so it is in the same total units as y.
    """
    out = {}
    for snap in SNAPS:
        a = sky_mean(snap, "dtm")
        if a is None:
            continue
        mgid, f4 = a
        ok = np.isfinite(f4) & (f4 > 0)
        if not np.any(ok):
            continue
        g, v = mgid[ok], F_ISM * f4[ok]
        order = np.argsort(g)          # searchsorted in measure() needs this
        out[snap] = (g[order], v[order])
        print(f"[xref] snap {snap:03d}: {int(ok.sum()):,} halos, "
              f"f_esc^4pi(dtm) median {np.median(v):.4f}, "
              f"range {v.min():.4f}-{v.max():.4f}", flush=True)
    return out


def measure(variant: str, xref: dict) -> dict:
    joint = np.zeros((X_EDGES.size - 1, Y_EDGES.size - 1))
    halos_per_x = np.zeros(X_EDGES.size - 1)
    n_det = np.zeros(LIMITS.size)
    sum_flos = np.zeros(LIMITS.size)
    sum_f4_det = np.zeros(LIMITS.size)
    n_parent, sum_f4_parent = 0, 0.0
    n_no_xref, n_off_axis = 0, 0
    per_snap = {}

    for snap in SNAPS:
        path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
        if not path.exists() or snap not in xref:
            continue
        with h5py.File(path, "r") as h:
            if "map" not in h or h["map"].shape[0] == 0:
                continue
            gid = np.asarray(h["gid"])
            mgid = np.asarray(h["massive_gid"])
            idx = np.searchsorted(gid, mgid)
            assert np.all(gid[idx] == mgid), "massive_gid does not index gid"
            # Ndot_int, not Ndot_int_corr. The map's sky average reproduces the
            # uncorrected f_esc to machine precision, so pairing it with the
            # corrected intrinsic rate would mix conventions: Ndot_int * f^LOS
            # is then exactly the escaping rate COLT transported in that
            # direction. Stars outside the emission sphere carry no sightline
            # information and so stay out of the survey luminosity.
            ndot = np.asarray(h["Ndot_int"])[idx]
            n_rows = h["map"].shape[0]
            # The dusty run's f_esc^4pi, aligned to THIS variant's map rows.
            # For variant="dtm" this reproduces the f4 computed below; for
            # "dustfree" it is the cross-variant lookup that puts both panels
            # on one axis. Halos the dusty run does not map get NaN and drop
            # out of the joint histogram. They still count toward the right
            # panel's parent, so that panel is unchanged by the axis switch.
            tg, tv = xref[snap]
            pos = np.clip(np.searchsorted(tg, mgid[:n_rows]), 0, tg.size - 1)
            xref_rows = np.where(tg[pos] == mgid[:n_rows], tv[pos], np.nan)
            s_nd = np.zeros(LIMITS.size)
            s_fl = np.zeros(LIMITS.size)
            s_f4 = np.zeros(LIMITS.size)
            s_n, s_sf = 0, 0.0
            for a in range(0, n_rows, ROW_CHUNK):
                b = min(a + ROW_CHUNK, n_rows)
                maps = np.clip(np.asarray(h["map"][a:b], dtype=np.float32), 0.0, None)
                f4 = F_ISM * maps.mean(axis=1, dtype=np.float64)
                nd = ndot[a:b]
                ok = np.isfinite(f4) & (f4 > 0) & np.isfinite(nd) & (nd > 0)
                if not np.any(ok):
                    continue
                maps, f4, nd = F_ISM * maps[ok], f4[ok], nd[ok]
                rt = xref_rows[a:b][ok]
                n_parent += int(ok.sum())
                sum_f4_parent += float(f4.sum())
                s_n += int(ok.sum())
                s_sf += float(f4.sum())

                # Joint histogram only: x is the dusty run's value, so a halo
                # that run does not map has no x and sits this one out.
                has_r = np.isfinite(rt) & (rt > 0)
                n_no_xref += int((~has_r).sum())
                n_off_axis += int(((rt < X_EDGES[0]) | (rt >= X_EDGES[-1]))[has_r].sum())
                lx = np.repeat(rt[has_r], maps.shape[1])
                ly = maps[has_r].ravel().astype(np.float64)
                # Drop what falls outside the axes rather than clipping it into
                # the edge bins, which built a spurious column at the left edge.
                ins = (lx >= X_EDGES[0]) & (lx < X_EDGES[-1])
                joint += np.histogram2d(
                    lx[ins], np.clip(ly[ins], Y_EDGES[0], Y_EDGES[-1] - 1e-9),
                    bins=(X_EDGES, Y_EDGES),
                )[0]
                halos_per_x += np.histogram(rt[has_r], bins=X_EDGES)[0]

                # Detected when Ndot_int * f_esc^LOS clears the limit. maps
                # already carry the ISM factor, so this is the total escaping
                # luminosity along that sightline.
                for k, lim in enumerate(LIMITS):
                    thr = (lim / nd).astype(np.float32)
                    hit = maps >= thr[:, None]
                    p = hit.sum(axis=1) / float(maps.shape[1])
                    n_det[k] += float(p.sum())
                    sum_flos[k] += float(np.where(hit, maps, 0.0).sum()) / maps.shape[1]
                    sum_f4_det[k] += float((p * f4).sum())
                    s_nd[k] += float(p.sum())
                    s_fl[k] += float(np.where(hit, maps, 0.0).sum()) / maps.shape[1]
                    s_f4[k] += float((p * f4).sum())
            if s_n:
                per_snap[snap] = {
                    "z": float(h.attrs["Redshift"]), "n": s_n,
                    "parent": s_sf / s_n, "n_det": s_nd,
                    "rep": np.where(s_nd > 0, s_fl / np.maximum(s_nd, 1e-30), np.nan),
                    "true": np.where(s_nd > 0, s_f4 / np.maximum(s_nd, 1e-30), np.nan),
                    "frac": s_nd / s_n,
                }
        print(f"[{variant}] snap {snap:03d} done, {n_parent:,} halos so far", flush=True)

    parent = sum_f4_parent / max(n_parent, 1)
    print(f"[{variant}] parent {n_parent:,} halos, <f_esc(4pi)>={parent:.4f}", flush=True)
    print(f"[{variant}] joint panel: {n_no_xref:,} halos without a matched "
          f"dusty f_esc^4pi, {n_off_axis:,} outside the x range "
          f"[{X_EDGES[0]:.3f}, {X_EDGES[-1]:.3f})", flush=True)
    return {
        "joint": joint, "halos_per_x": halos_per_x, "parent": parent,
        "n_parent": n_parent, "frac": n_det / max(n_parent, 1), "n_det": n_det,
        "rep": np.where(n_det > 0, sum_flos / np.maximum(n_det, 1e-30), np.nan),
        "true": np.where(n_det > 0, sum_f4_det / np.maximum(n_det, 1e-30), np.nan),
        "per_snap": per_snap,
    }


def draw_joint(ax, d, title, cm):
    # Curves run the full width; only columns holding nothing are skipped.
    joint, thin = d["joint"], d["halos_per_x"] < N_MIN_CURVE
    col = joint.sum(axis=1, keepdims=True)
    pdf = np.where(col > 0, joint / np.maximum(col, 1e-30), np.nan)
    # An empty bin inside a populated column is a real zero, not missing data.
    # Left at 0 it is invalid under LogNorm and gets painted with the "bad"
    # colour, which speckled the floor white. Push it just under vmin.
    pdf = np.where((col > 0) & (joint == 0.0), 1e-6, pdf)
    im = ax.pcolormesh(X_EDGES, Y_EDGES, pdf.T,
                       norm=mcolors.LogNorm(vmin=1e-4, vmax=1.0),
                       cmap=cm, rasterized=True)
    xc = 0.5 * (X_EDGES[:-1] + X_EDGES[1:])
    yc = 0.5 * (Y_EDGES[:-1] + Y_EDGES[1:])
    med, p16, p84 = [], [], []
    for i in range(X_EDGES.size - 1):
        if thin[i] or joint[i].sum() == 0:
            med.append(np.nan), p16.append(np.nan), p84.append(np.nan)
            continue
        c = np.cumsum(joint[i]) / joint[i].sum()
        med.append(np.interp(0.50, c, yc))
        p16.append(np.interp(0.16, c, yc))
        p84.append(np.interp(0.84, c, yc))
    ax.plot(xc, p16, color="white", lw=LW_PCT, ls=(0, (4, 2.4)), zorder=3)
    ax.plot(xc, p84, color="white", lw=LW_PCT, ls=(0, (4, 2.4)), zorder=3)
    ax.plot(xc, med, color="white", lw=LW_MED, zorder=4)
    # y = x. In the dusty panel it is equality, a sightline against its own
    # all-sky mean. In the dust-free panel both axes are still the same units
    # but different runs, so the line marks where taking the dust out changes
    # nothing, and the height of the data above it is what dust removes.
    ax.plot([0.0, F_ISM], [0.0, F_ISM], color="#39d0ff", lw=LW_EQ,
            ls=(0, (1.6, 1.8)), zorder=5)
    ax.set_xlim(PLOT_XMIN, X_EDGES[-1])
    ax.set_ylim(Y_EDGES[0], Y_EDGES[-1])
    # Same spacing on both axes: they carry the same quantity again, and two
    # different ladders invite comparing unequal steps by eye.
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.MultipleLocator(0.05))
        axis.set_minor_locator(mticker.MultipleLocator(0.01))
    # No per-panel x label: both panels now carry the same x, so it is written
    # once, centred above the pair, in main(). The in-panel title is what says
    # which variant's f_esc^LOS the y axis holds.
    ax.text(0.955, 0.055, title, transform=ax.transAxes, ha="right", va="bottom",
            color="white", fontsize=plt.rcParams["font.size"],
            path_effects=[pe.Stroke(linewidth=2.0, foreground="0.15"), pe.Normal()])
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="ignore the cached measurement and reread the maps")
    args = ap.parse_args()
    setup_style()
    res = None if args.rebuild else load_cache()
    if res is None:
        xref = dtm_reference()
        res = {v: measure(v, xref) for v, _ in VARIANTS}
        save_cache(res)

    # Compress the three plotting boxes vertically without shrinking the type.
    side, left, right, bottom, top = 3.2, 0.9, 0.35, 0.8, 0.8
    panel_height = 0.68 * side
    fw, fh = left + side + right, bottom + 3 * panel_height + top
    fig = plt.figure(figsize=(fw, fh))
    L, R = left / fw, (left + side) / fw
    B, S, M, T = [(bottom + i * panel_height) / fh for i in range(4)]
    ax0 = fig.add_axes([L, M, R - L, T - M])
    ax1 = fig.add_axes([L, S, R - L, M - S], sharex=ax0, sharey=ax0)
    cax = ax0.inset_axes([0.07, 0.75, 0.38, 0.035])
    axr = fig.add_axes([L, B, R - L, S - B])

    cm = plt.get_cmap("magma").copy()
    cm.set_under(cm(0.0))
    # Grey, not white: the dust-free panel has almost no halos at low f_esc, so
    # a wide strip of it is masked, and left white it reads as an unfinished
    # figure rather than as the absence of galaxies that it is. Same convention
    # as the no-source regions of the showcase figure.
    cm.set_bad("0.86")
    for ax, (v, title) in zip((ax0, ax1), VARIANTS):
        im = draw_joint(ax, res[v], title, cm)
        ax.xaxis.set_label_position("top")
        ax.tick_params(axis="both", which="both", color="white", labelcolor="black")
        ax.tick_params(axis="both", which="major", length=6.0, width=1.3)
        ax.tick_params(axis="both", which="minor", length=3.5, width=1.0)
        ax.tick_params(axis="x", which="both", top=True, bottom=False,
                       labeltop=ax is ax0, labelbottom=False)
        ax.set_ylabel(r"$f_{\rm esc}^{\rm LOS}$")
    fig.text((L + R) / 2, T + 0.39 / fh, XAXIS_LABEL, ha="center", va="bottom",
             fontsize=plt.rcParams["axes.labelsize"])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal",
                      ticks=[1e-4, 1e-2, 1.0])
    cb.ax.xaxis.set_label_position("top")
    cb.set_label(r"$P(f_{\rm esc}^{\rm LOS}\,|\,f_{\rm esc}^{4\pi})$",
                 color="white", labelpad=12)
    cb.ax.tick_params(axis="x", which="both", top=False, bottom=True,
                      labeltop=False, labelbottom=True, colors="white")
    cb.minorticks_off()
    cb.outline.set_edgecolor("white")

    # Pooled over every epoch, both variants. The per-epoch split was tried and
    # dropped as too busy for the panel; its numbers go to the summary file
    # instead, where the text can quote them.
    styles = {"dtm": ("#c1341c", "#e08a72"), "dustfree": ("#1f4e9c", "#7ea3d8")}
    for v, title in VARIANTS:
        d = res[v]
        ok = np.isfinite(d["rep"]) & (d["n_det"] >= 50.0)
        c_rep, c_true = styles[v]
        # Shortened from the full quantity names: at fig01c's legend size the
        # long forms ran wider than the panel.
        # Symbol first, variant after: the quantity is what distinguishes the
        # two lines of a pair, and it says "reported" and "true" by itself.
        axr.plot(d["frac"][ok], d["rep"][ok] / d["parent"], color=c_rep, lw=1.7,
                 label=rf"$\langle f_{{\rm esc}}^{{\rm LOS}}\rangle$, {title}")
        axr.plot(d["frac"][ok], d["true"][ok] / d["parent"], color=c_true, lw=1.7,
                 ls=(0, (4.5, 2.0)),
                 label=rf"$\langle f_{{\rm esc}}^{{4\pi}}\rangle$, {title}")
    axr.axhline(1.0, color="0.4", lw=0.8, ls=(0, (4, 3)), zorder=0)
    axr.set_xscale("log")
    axr.set_ylim(top=1.28)
    axr.yaxis.set_major_locator(mticker.FixedLocator([0.7, 0.8, 0.9, 1.0, 1.1]))
    # "the" dropped: at the larger label size the full phrase ran past the
    # panel and lost its last word.
    axr.set_xlabel("Fraction Above Luminosity Cut")
    # "Parent" read as jargon on the axis. The subscript says the same thing and
    # the caption defines it: every mapped halo at that epoch, cut or not.
    axr.set_ylabel(r"$\langle f_{\rm esc}\rangle\ /\ \langle f_{\rm esc}^{4\pi}\rangle_{\rm all}$")
    axr.tick_params(axis="x", which="both", top=False)
    legend_handles = [
        Line2D([], [], color=styles["dtm"][0], lw=1.7, label="With dust"),
        Line2D([], [], color="0.25", lw=1.7,
               label=r"$\langle f_{\rm esc}^{\rm LOS}\rangle$"),
        Line2D([], [], color=styles["dustfree"][0], lw=1.7, label="Dust-free"),
        Line2D([], [], color="0.25", lw=1.7, ls=(0, (4.5, 2.0)),
               label=r"$\langle f_{\rm esc}^{4\pi}\rangle$"),
    ]
    axr.legend(handles=legend_handles, loc="upper left", ncol=2, handlelength=1.2,
               handletextpad=0.4, columnspacing=0.8, borderaxespad=0.2,
               borderpad=0.1, labelspacing=0.0)
    for ax in (ax0, ax1, axr):
        ax.set_box_aspect(panel_height / side)
        ax.yaxis.set_label_coords(-0.145, 0.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "fig16_sightline_bias_v2"
    from lyc_plot_style import compact_figure_bbox
    from matplotlib.transforms import Bbox
    export_bbox = compact_figure_bbox(fig, top=0, pad=0.025)
    # Matplotlib's layout bounds can omit the horizontal extent of an xlabel.
    xlabel_bbox = axr.xaxis.label.get_window_extent(fig.canvas.get_renderer())
    xlabel_bbox = xlabel_bbox.transformed(fig.dpi_scale_trans.inverted())
    export_bbox = Bbox.union([export_bbox, xlabel_bbox.padded(0.025)])
    fig.savefig(f"{stem}.pdf", bbox_inches=export_bbox)
    fig.savefig(f"{stem}.png", dpi=250, bbox_inches=export_bbox)
    with open(f"{stem}_summary.txt", "w") as fh:
        fh.write(f"f_esc_ISM {F_ISM}\naxes carry total f_esc = f_ISM * f_resolved\n")
        for v, _ in VARIANTS:
            d = res[v]
            fh.write(f"{v} parent_halos {d['n_parent']} "
                     f"parent_mean_total_f4pi {d['parent']:.6f}\n")
        fh.write("variant limit detected_fraction reported_over_parent true_over_parent\n")
        for v, _ in VARIANTS:
            d = res[v]
            for k in range(LIMITS.size):
                if d["n_det"][k] >= 50.0:
                    fh.write(f"{v} {LIMITS[k]:.4e} {d['frac'][k]:.5f} "
                             f"{d['rep'][k]/d['parent']:.4f} "
                             f"{d['true'][k]/d['parent']:.4f}\n")
        fh.write("\nper-epoch (dtm), each normalised to its own parent\n")
        fh.write("snap z n_halos parent detected_fraction reported true\n")
        for snap, e in sorted(res["dtm"]["per_snap"].items()):
            for k in range(LIMITS.size):
                if e["n_det"][k] >= 50.0 and e["frac"][k] < 0.99:
                    fh.write(f"{snap:03d} {e['z']:.3f} {e['n']} {e['parent']:.5f} "
                             f"{e['frac'][k]:.5f} {e['rep'][k]/e['parent']:.4f} "
                             f"{e['true'][k]/e['parent']:.4f}\n")
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        shutil.copy2(f"{stem}.{ext}", TEXT_FIG_DIR / f"{stem.name}.{ext}")
    print(f"[saved] {stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
