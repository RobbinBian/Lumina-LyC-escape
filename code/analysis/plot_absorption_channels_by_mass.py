#!/usr/bin/env python3
"""
LyC opacity channels at fixed halo mass.

Companion to plot_global_absorption_channels.py (fig01c).  That figure shows
the HI and dust absorption channels summed over the whole population, which
cannot separate the growth of opacity *within* galaxies of a given mass from
the migration of the photon budget into more opaque massive systems.  Here the
same photon-rate-weighted channel fractions are computed inside the halo mass
bins of Figure 4 (fig01b), so the at-fixed-mass statement can be read directly.

As in fig01c the decomposition is of the *resolved* budget: the unresolved
birth-cloud attenuation factor is not applied, and no outside-star correction
is used, so f_esc + f_HI + f_abs + f_HeI + f_HeII = 1 within each bin.

2026-08-08 (Aaron): plotting f_HI and f_abs as fractions of the intrinsic
budget implicitly folds in f_esc, so a bin's curve moves whenever its escape
fraction moves even if the *mix* of what gets absorbed is unchanged. Each
channel is instead plotted as a share of the absorbed budget only,
f_HI/(f_HI+f_HeI+f_HeII+f_abs) and f_abs/(f_HI+f_HeI+f_HeII+f_abs), which
removes f_esc from the ratio and isolates the opacity-channel question Aaron
asked for. f_abs is the dust channel throughout, matching the catalog field.

2026-08-11: this module still computes both the HI and dust shares (and
still writes both to the summary file), but only renders the dust one. The
HI panel was dropped from the figure -- its one load-bearing number (HI
takes 87-93% of the absorbed budget in every bin below 1e11 Msun) moved into
main.tex prose instead. The surviving output is a single dust panel, saved
as fig14b_dust_channel_share_by_mass and placed in the dust discussion
section next to fig14, not in this figure's old fig01e slot.
"""

from __future__ import annotations

from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FixedFormatter, FixedLocator, LogLocator, MultipleLocator

from plot_global_emissivity_overview import MHALO_BINS, cosmic_time_gyr, line_outline, read_plot_cosmology


def setup_style() -> None:
    # Same typography as fig01c, whose figure this one sits beside.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.8,
            # 2026-08-12: axis and tick type matched to
            # fig21f_bh_activity_fesc_violin_massgrid.pdf, which renders at
            # 12.97pt / 11.35pt once LaTeX scales it to \textwidth. Raw
            # values here are that target scaled by this figure's own
            # natural PDF width against \columnwidth.
            "axes.labelsize": 14.33,
            "xtick.labelsize": 12.54,
            "ytick.labelsize": 12.54,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Channel provenance.  The paper's fiducial global budget (fig01b) is built
# from the dust-free run, so the HI and helium channels are taken from there
# too and are directly commensurate with it.  Dust absorption does not exist in
# that configuration (f_abs == 0 identically), so that one channel is read from
# the matched dust run.
VARIANTS = ("dustfree", "dtm")
CHANNEL_VARIANT = {"esc": "dustfree", "hi": "dustfree", "hei": "dustfree", "heii": "dustfree", "dust": "dtm"}
CHUNK = 1_500_000
# 2026-08-08: 126/136 (z=4.495, 4.004) dropped. Below z=4.75 the run switches to
# a uniform UV background (PLOT_SNAP_MAX in plot_global_emissivity_overview.py),
# so these are provisional, dwarf-backfill-incomplete outputs under a different
# physics configuration, not more of the same series -- same reason fig01b and
# fig15 stop at z=4.75. This also removes the need for the provisional-band
# shading below, since nothing in SNAPS falls under it any more.
# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# v3 (2026-08-08): SNAPS changed (126/136 dropped), so v2's cached rows no
# longer match what this module would compute.
CACHE = CACHE_DIR / "absorption_channels_by_mhalo_v3_paired_all15.npz"

# Ascending in mass, mirroring the (descending) legend order of MHALO_BINS in
# fig01b; colors and labels are taken from there so the two figures key the
# same way.
_BINS_ASC = tuple(reversed(MHALO_BINS))
BIN_LABELS = tuple(entry[0] for entry in _BINS_ASC)
BIN_COLORS = tuple(entry[3] for entry in _BINS_ASC)
# Interior edges in log10(M_200 / Msun): 8, 9, 10, 11.
BIN_EDGES = np.asarray([entry[2] for entry in _BINS_ASC[:-1]], dtype=np.float64)
N_BINS = len(_BINS_ASC)

# The <10^8 bin is dropped from this figure rather than merely faded as in
# fig01b.  Its emissivity there comes almost entirely from the outside-star
# correction, which is deliberately not applied to this resolved decomposition,
# so the bin retains only 6-200 halos per snapshot and its channel fractions
# are pure shot noise.  It is still accumulated into the cache and printed in
# the summary file.
DROP_LABELS = (r"$<10^8$",)
# A bin needs this many halos before its photon-rate-weighted channel fractions
# are meaningful.  This removes the >10^11 bin above z ~ 9, consistent with
# z = 8.9 being the earliest epoch at which the massive end can be measured
# (Section 4.1).
MIN_HALOS = 1000

CHANNELS = ("int", "esc", "hi", "dust", "hei", "heii")


def available_snaps() -> list[int]:
    """Snapshots for which BOTH variants exist -- the pairing is the point."""
    found: set[int] = set()
    for snap in SNAPS:
        if all((CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5").exists() for variant in VARIANTS):
            found.add(snap)
    return [snap for snap in SNAPS if snap in found]


def gids_match(snap: int) -> bool:
    """True when the two variants store the same halos in the same row order."""
    handles = [h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{v}.hdf5", "r") for v in VARIANTS]
    try:
        if handles[0]["gid"].shape[0] != handles[1]["gid"].shape[0]:
            return False
        n = handles[0]["gid"].shape[0]
        for start in range(0, n, 8 * CHUNK):
            stop = min(start + 8 * CHUNK, n)
            if not np.array_equal(handles[0]["gid"][start:stop], handles[1]["gid"][start:stop]):
                return False
    finally:
        for handle in handles:
            handle.close()
    return True


def compute_snapshot(snap: int, variant: str) -> dict | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if not path.exists():
        return None
    try:
        handle_cm = h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024)
    except OSError as exc:
        print(f"[skip {snap:03d}] cannot open {path.name}: {exc}", flush=True)
        return None

    with handle_cm as handle:
        z = float(handle.attrs["Redshift"])
        mass_unit = 1.0e10 / float(handle.attrs.get("HubbleParam", 1.0))
        n_total = int(handle["Ndot_int"].shape[0])
        totals = {key: np.zeros(N_BINS, dtype=np.float64) for key in CHANNELS}
        counts = np.zeros(N_BINS, dtype=np.int64)

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
            fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)
            fhi = np.asarray(handle["f_HI"][start:stop], dtype=np.float64)
            fdust = np.asarray(handle["f_abs"][start:stop], dtype=np.float64)
            fhe_i = np.asarray(handle["f_HeI"][start:stop], dtype=np.float64)
            fhe_ii = np.asarray(handle["f_HeII"][start:stop], dtype=np.float64)
            mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * mass_unit
            valid = (
                np.isfinite(ndot)
                & (ndot > 0.0)
                & np.isfinite(fesc)
                & np.isfinite(fhi)
                & np.isfinite(fdust)
                & np.isfinite(fhe_i)
                & np.isfinite(fhe_ii)
                & np.isfinite(mhalo)
                & (mhalo > 0.0)
            )
            if not np.any(valid):
                continue

            ndot = ndot[valid]
            values = {
                "int": np.ones_like(ndot),
                "esc": np.clip(fesc[valid], 0.0, 1.0),
                "hi": np.clip(fhi[valid], 0.0, 1.0),
                "dust": np.clip(fdust[valid], 0.0, 1.0),
                "hei": np.clip(fhe_i[valid], 0.0, 1.0),
                "heii": np.clip(fhe_ii[valid], 0.0, 1.0),
            }
            which = np.digitize(np.log10(mhalo[valid]), BIN_EDGES)
            counts += np.bincount(which, minlength=N_BINS)
            for key in CHANNELS:
                totals[key] += np.bincount(which, weights=ndot * values[key], minlength=N_BINS)

    print(f"[snap {snap:03d}/{variant}] z={z:.2f} N={int(counts.sum()):,} per-bin={counts.tolist()}", flush=True)
    return {"snap": snap, "z": z, "counts": counts, **{f"total_{key}": totals[key] for key in CHANNELS}}


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        return {key: value for key, value in np.load(CACHE).items()}

    snaps = available_snaps()
    matched = {snap: gids_match(snap) for snap in snaps}
    for snap, ok in matched.items():
        if not ok:
            print(f"[warn snap {snap:03d}] dtm and dustfree rows are NOT gid-aligned", flush=True)
    print(f"[info] gid-aligned in {sum(matched.values())}/{len(snaps)} snapshots", flush=True)

    per_variant = {}
    for variant in VARIANTS:
        rows = [row for snap in snaps if (row := compute_snapshot(snap, variant)) is not None]
        rows.sort(key=lambda row: float(row["z"]))
        per_variant[variant] = rows

    reference = per_variant[VARIANTS[0]]
    payload: dict[str, np.ndarray] = {
        "snap": np.asarray([row["snap"] for row in reference], dtype=np.int32),
        "z": np.asarray([row["z"] for row in reference], dtype=np.float64),
        "gid_aligned": np.asarray([matched[row["snap"]] for row in reference], dtype=bool),
    }
    for variant, rows in per_variant.items():
        payload[f"counts_{variant}"] = np.vstack([row["counts"] for row in rows]).astype(np.int64)
        for key in CHANNELS:
            payload[f"{variant}_total_{key}"] = np.vstack([row[f"total_{key}"] for row in rows]).astype(np.float64)

    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.full(np.shape(num), np.nan, dtype=np.float64), where=den > 0.0)


def plot(force: bool = False) -> Path:
    setup_style()
    data = build_cache(force=force)

    order = np.argsort(np.asarray(data["z"], dtype=np.float64))[::-1]
    z = np.asarray(data["z"], dtype=np.float64)[order]
    snap = np.asarray(data["snap"], dtype=np.int32)[order]
    # Shape (n_snap, n_bin), one set per variant.
    counts = {v: np.asarray(data[f"counts_{v}"], dtype=np.int64)[order] for v in VARIANTS}
    totals = {
        v: {key: np.asarray(data[f"{v}_total_{key}"], dtype=np.float64)[order] for key in CHANNELS}
        for v in VARIANTS
    }
    # Photon-rate-weighted channel fraction inside each mass bin, and summed
    # over all bins.  Each channel is normalised by the intrinsic budget of the
    # run it came from, so every fraction is internally consistent.
    def channel(key):
        t = totals[CHANNEL_VARIANT[key]]
        return ratio(t[key], t["int"]), ratio(t[key].sum(axis=1), t["int"].sum(axis=1))

    fracs, global_fracs = {}, {}
    for key in ("esc", "hi", "dust", "hei", "heii"):
        fracs[key], global_fracs[key] = channel(key)

    # Share of the *absorbed* budget only (f_esc divided out), per Aaron's
    # request: f_HI/(f_HI+f_HeI+f_HeII+f_abs) and f_abs/(...). hi/hei/heii come
    # from the dust-free run and dust from the matched dust run, exactly as in
    # fig01c, so the sum is the same cross-run "resolved absorbed budget"
    # construction already used there.
    absorbed = fracs["hi"] + fracs["hei"] + fracs["heii"] + fracs["dust"]
    global_absorbed = global_fracs["hi"] + global_fracs["hei"] + global_fracs["heii"] + global_fracs["dust"]
    shares = {"hi": ratio(fracs["hi"], absorbed), "dust": ratio(fracs["dust"], absorbed)}
    global_shares = {
        "hi": ratio(global_fracs["hi"], global_absorbed),
        "dust": ratio(global_fracs["dust"], global_absorbed),
    }

    # Blank out sparsely populated (snapshot, bin) pairs in the plotted curves
    # only; the summary file keeps every value together with its halo count.
    # Both channels in the share ratio span both runs (hi/hei/heii from
    # dustfree, dust from dtm), so a bin is blanked if either run is thin there.
    thin = (counts["dustfree"] < MIN_HALOS) | (counts["dtm"] < MIN_HALOS)
    plot_shares = {key: np.where(thin, np.nan, value) for key, value in shares.items()}
    show = [index for index in range(N_BINS) if BIN_LABELS[index] not in DROP_LABELS]

    omega_m, omega_l, hubble = read_plot_cosmology(int(snap[0]) if snap.size else None)

    def x_from_z(z_values: np.ndarray | float) -> np.ndarray:
        return -cosmic_time_gyr(z_values, omega_m=omega_m, omega_l=omega_l, h=hubble)

    x_plot = x_from_z(z)
    z_major = np.asarray([5, 6, 7, 8, 10, 12, 15], dtype=np.float64)
    z_major = z_major[(z_major >= np.nanmin(z) - 0.18) & (z_major <= np.nanmax(z) + 0.18)]
    x_major = x_from_z(z_major)
    time_major = np.asarray([0.3, 0.4, 0.6, 0.8, 1.0, 1.2], dtype=np.float64)
    time_min, time_max = float(np.nanmin(-x_plot)), float(np.nanmax(-x_plot))
    time_major = time_major[(time_major >= time_min - 0.03) & (time_major <= time_max + 0.03)]

    # 2026-08-11: the HI panel was dropped -- its one load-bearing number
    # (HI takes 87-93% of the absorbed budget in every bin below 1e11 Msun)
    # is now stated in prose instead, alongside a one-line note on helium's
    # ~5% share, so a whole panel wasn't needed to carry a single number. The
    # dust panel is unchanged but moved out of this module's figure slot in
    # main.tex into the dust discussion section, next to fig14.
    # Widened from 3.4in: the y-label carries a full fraction expression at
    # the enlarged (fig21f-matched) font and needs the extra width to sit
    # inside the fixed left margin below rather than running off the canvas.
    # Height raised from 2.85in for the same reason: the y-label carries the
    # full fraction expression and needs the extra vertical room to fit
    # alongside the panel rather than overrunning it.
    fig, ax = plt.subplots(1, 1, figsize=(3.75, 3.45))
    key = "dust"
    ylabel = r"$f_{\rm abs}\,/\,(f_{\rm HI}\!+\!f_{\rm HeI}\!+\!f_{\rm HeII}\!+\!f_{\rm abs})$"

    # Line weights and stroke match fig01c (plot_global_absorption_channels.py):
    # 2.75 for the solid "all halos" curve, 3.05 for the solid per-bin ones,
    # both outlined with a 1.45pt-wider white stroke.
    ax.plot(
        x_plot,
        global_shares[key],
        color="0.25",
        lw=2.75,
        ls="-",
        zorder=6,
        label="All halos",
        path_effects=line_outline(2.75, extra=1.45),
    )
    for index in reversed(show):
        ax.plot(
            x_plot,
            plot_shares[key][:, index],
            color=BIN_COLORS[index],
            lw=3.05,
            zorder=5,
            label=BIN_LABELS[index],
            path_effects=line_outline(3.05, extra=1.45),
        )
    # No explicit fontsize (was 7.6, a leftover from before axes.labelsize
    # was matched to fig21f): this now inherits like the x-label already did.
    ax.set_ylabel(ylabel)
    ax.tick_params(which="both", direction="in", top=False, right=True)

    # The dust share spans nearly five decades across the mass bins (from
    # ~1e-5 in the least massive to ~0.7 in the most), climbing by roughly a
    # decade per mass-bin step at fixed z (x8, x48, x50 between successive
    # bins at z=4.75) -- a clean multiplicative scaling with halo mass that a
    # linear 0-1 axis collapses into "three flat lines near zero."  Log scale
    # is what makes that scaling visible.
    ax.set_yscale("log")
    # Major ticks pinned to every decade: LogLocator's automatic thinning
    # drops to every other decade once the tick type is enlarged, which
    # silently lost the 10^0 label at the top when this was matched to fig21f.
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=100))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.set_ylim(1.0e-5, 1.0)

    # Anchored tight to the top-right corner and narrowed (small font, short
    # handles, single column) so the box clears the ">1e11" curve, which is
    # only shown out to z=8.9 (MIN_HALOS cut), and the "all halos" solid
    # curve, which has already dropped below y~0.02 by z~8.3 -- the region
    # above and to the right of both is empty of data.
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=1,
        title=r"$M_{\rm halo}\ [{\rm M_\odot}]$",
        fontsize=10.6,
        columnspacing=0.6,
        handlelength=1.0,
        handletextpad=0.3,
        labelspacing=0.16,
        borderaxespad=0.35,
        # 2026-08-22: semi-transparent backing rather than frameon=False. The
        # box sits over an empty corner at most epochs, but the ">1e11" curve
        # reaches into it at the low-z end, and bare text on top of a curve
        # is harder to read than text on a wash.
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.78,
    )
    legend.set_zorder(20)
    legend.get_title().set_fontsize(11.0)

    ax.set_xlabel("Redshift")
    ax.xaxis.set_major_locator(FixedLocator(x_major))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:.0f}" for tick in z_major]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    pad = 0.035 * max(float(np.nanmax(x_plot) - np.nanmin(x_plot)), 1.0e-3)
    ax.set_xlim(float(np.nanmin(x_plot) - pad), float(np.nanmax(x_plot) + pad))

    sec = ax.secondary_xaxis(
        "top",
        functions=(lambda xx: -np.asarray(xx, dtype=np.float64), lambda tt: -np.asarray(tt, dtype=np.float64)),
    )
    sec.set_xlabel("Time [Gyr]", labelpad=3.0)
    sec.set_xticks(time_major)
    sec.set_xticklabels([f"{tick:.1f}" for tick in time_major])
    sec.xaxis.set_minor_locator(MultipleLocator(0.1))
    sec.tick_params(which="both", direction="in", pad=2.0)

    out = OUT_DIR / "fig14b_dust_channel_share_by_mass.png"
    # left raised from 0.175 alongside the figsize widening above, for the
    # same reason: room for the y-label at the enlarged font.
    fig.subplots_adjust(left=0.205, right=0.965, bottom=0.155, top=0.845)
    # Trim the right exterior margin without changing the other edges.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    export_bbox = Bbox.from_extents(0.0, 0.0, tight.x1 + 0.025,
                                    fig.get_figheight())
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0)
    plt.close(fig)

    write_summary(data, fracs, global_fracs, shares, global_shares, z, snap)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)

    # 2026-08-22: this script had no copy step, so text/fig kept whatever
    # render was placed there by hand and silently went stale across edits.
    import shutil

    text_fig = ROOT / "text" / "fig" / "fig14b_dust_channel_share_by_mass.pdf"
    text_fig.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    shutil.copy2(out, text_fig.with_suffix(".png"))
    print(f"[sync] {text_fig}", flush=True)
    return out


def write_summary(
    data: dict[str, np.ndarray],
    fracs: dict[str, np.ndarray],
    global_fracs: dict[str, np.ndarray],
    shares: dict[str, np.ndarray],
    global_shares: dict[str, np.ndarray],
    z: np.ndarray,
    snap: np.ndarray,
) -> None:
    order = np.argsort(np.asarray(data["z"], dtype=np.float64))[::-1]
    counts_by_variant = {v: np.asarray(data[f"counts_{v}"], dtype=np.int64)[order] for v in VARIANTS}
    # The escape and HI columns come from the dust-free run, so index halo
    # counts with that run's numbers.
    counts = counts_by_variant[CHANNEL_VARIANT["hi"]]
    thin_both = (counts_by_variant["dustfree"] < MIN_HALOS) | (counts_by_variant["dtm"] < MIN_HALOS)
    aligned = np.asarray(data["gid_aligned"], dtype=bool)[order]
    lines = [
        "LyC opacity channels inside halo mass bins",
        "channel provenance: " + ", ".join(f"{k}={v}" for k, v in sorted(CHANNEL_VARIANT.items())),
        "each channel is normalised by the intrinsic budget of the run it came from",
        "resolved budget; birth-cloud factor and outside-star correction are not applied",
        "share_fHI and share_fabs are shares of the absorbed budget only "
        "(f_HI+f_HeI+f_HeII+f_abs=1), with f_esc divided out",
        f"dtm/dustfree rows gid-aligned in {int(aligned.sum())}/{aligned.size} snapshots",
        "mass bins (log10 M_200/Msun): " + ", ".join(BIN_LABELS),
        "",
        "snap z bin N frac_fesc frac_fHI frac_fabs_dust share_fHI share_fabs",
    ]
    labels = list(BIN_LABELS) + ["all"]
    for i in range(z.size):
        for j, label in enumerate(labels):
            if label == "all":
                values = [global_fracs[key][i] for key in ("esc", "hi", "dust")]
                values += [global_shares["hi"][i], global_shares["dust"][i]]
                n_halo = int(counts[i].sum())
            else:
                values = [fracs[key][i, j] for key in ("esc", "hi", "dust")]
                share_hi = np.nan if thin_both[i, j] else shares["hi"][i, j]
                share_dust = np.nan if thin_both[i, j] else shares["dust"][i, j]
                values += [share_hi, share_dust]
                n_halo = int(counts[i, j])
            lines.append(
                f"{snap[i]:03d} {z[i]:.6f} {label:>16s} {n_halo:>10d} " + " ".join(f"{v:.8f}" for v in values)
            )

    # Decline of the resolved escape fraction at fixed halo mass -- this is the
    # "factor of 1.6-1.9 at fixed halo mass" quoted in the text.  The baseline
    # is z = 11.93, the first snapshot of the merged range plotted in fig01b,
    # and the endpoint is z = 4.75, the last complete output.
    idx_first = int(np.argmin(np.abs(z - 11.93)))
    idx_last = int(np.argmin(np.abs(z - 4.75)))
    lines += ["", f"resolved f_esc ratio z={z[idx_first]:.2f} -> z={z[idx_last]:.2f} (blank where N < {MIN_HALOS})"]
    for j, label in enumerate(list(BIN_LABELS) + ["all"]):
        if label == "all":
            first, last = global_fracs["esc"][idx_first], global_fracs["esc"][idx_last]
        else:
            enough = counts[idx_first, j] >= MIN_HALOS and counts[idx_last, j] >= MIN_HALOS
            first = fracs["esc"][idx_first, j] if enough else np.nan
            last = fracs["esc"][idx_last, j] if enough else np.nan
        ratio_val = first / last if np.isfinite(last) and last > 0 else np.nan
        lines.append(
            f"{label:>16s} f_esc({z[idx_first]:.2f})={first:.4f} "
            f"f_esc({z[idx_last]:.2f})={last:.4f} ratio={ratio_val:.3f}"
        )

    summary = OUT_DIR / "fig14b_dust_channel_share_by_mass_summary.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {summary}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the catalog cache")
    args = parser.parse_args()
    plot(force=args.force)


if __name__ == "__main__":
    main()
