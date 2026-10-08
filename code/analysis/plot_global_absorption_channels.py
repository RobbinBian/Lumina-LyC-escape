#!/usr/bin/env python3
"""
Global LyC photon fate decomposition.

For each merged DTM catalog, decompose photons that enter the resolved
halo-scale radiative transfer into escaped, HI-absorbed, dust-absorbed, and
helium absorption channels.
"""

from __future__ import annotations

from pathlib import Path
import re

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, MultipleLocator, NullLocator

import smith_plot_style as smith
from plot_global_emissivity_overview import cosmic_time_gyr, read_plot_cosmology


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            # 2026-08-11: sized so that the rendered text matches fig06c once
            # LaTeX scales this PDF to \columnwidth.
            "font.size": 11.9,
            "axes.labelsize": 12.9,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 10.0,
            "axes.linewidth": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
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

VARIANT = "dtm"
F_ESC_CLOUD = 0.18
CHUNK = 1_500_000
PLOT_Z_MIN = 4.75
# 2026-07-29: 074, 126 and 136 removed.
#   - 074: group-catalogue vintage CROSSED. Halo masses come from the re-run
#     SUBFIND catalogue but f_esc was computed against the pre-swap one; 25.31%
#     of its Ndot_int>0 rows sit on haloes with GroupLenType[:,4]==0 in the
#     current catalogue, carrying 20.8% of its ionizing-photon budget. Fatal
#     here because this figure integrates globally. (111 is crossed too but was
#     never in this SNAPS list.) See code/analysis/_diag_runtime_vintage_all.py.
#   - 126, 136: below z = 4.75 the run switches to a uniform UV background, so
#     the ionizing field is imposed rather than predicted ("the radiation-field
#     strength is no longer a simulation prediction" -- official caveats page),
#     and the radiation field drops from six frequency bins to one. Measured
#     effective Gamma_HI falls 1.37e-12 -> 2.90e-13 s^-1 across the boundary.
#
# 102/106 ADDED 2026-07-29 (z = 5.73 and 5.50, filling the 5.99 -> 4.75 gap).
# They are missing the whole `_corr` family including `Ndot_esc_corr` -- the
# outside-star correction was never run after they were merged -- which is why
# fig01b excludes them. It does not matter here: this figure reads only
# Ndot_int, f_esc, f_HI, f_abs, f_HeI and f_HeII, all present in both, and by
# construction plots the RESOLVED decomposition with no outside-star or
# birth-cloud term. Every curve therefore uses the same six fields.
# 2026-08-14: 074, 111 and 116 ADDED. 074 was excluded for group-catalogue
# vintage crossing and for missing the `_corr` family; both are fixed by the
# newgc rebuild promoted into production. _diag_runtime_vintage_all.py now
# returns 0.00% crossed rows for 74/86/97/102/106/111/116, and 074 and 111
# both carry all eleven `_corr` fields, finite and positive throughout.
# 086 ADDED as well. Its exclusion rested on a star-proxy ratio read as "half
# computed", but that statistic is monotonic in redshift and 092/097/116 --
# all plotted here without question -- score 0.633, 0.667 and 0.803 against
# the same nominal 0.82 threshold. Only z=4.75 clears it. See the note in
# plot_global_emissivity_overview.py for the full table.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
EXCLUDED_SNAPS = (126, 136)
# v2: SNAPS changed, so the no086_v1 cache is not reusable. New name rather
# than an overwrite -- the old cache stays so the previous figure reproduces.
# v3: SNAPS changed again (066 added), same reasoning.
CACHE = CACHE_DIR / "global_absorption_channels_resolved_no086_v3.npz"

# Aaron, 18 June: "change ylim to have fewer orders of magnitude, maybe even
# 1e45 can be the lower limit". Everything above 1e45 is kept; the dust and
# HeII channels run off the bottom at the highest redshifts, where they carry
# 1e-6 of the budget and only stretched the panel.
Y_LIMITS = (1.0e45, 1.5e52)

FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 1.35

COLORS = {
    "int": "#2b2b2b",
    "esc": "#4E6FA6",
    "hi": "#2F8F7A",
    "dust": "#A97038",
    "hei": "#8E6AA8",
    "heii": "#8F3D58",
}

LABELS = {
    "int": r"$\dot n_{\rm int}$",
    "esc": r"$\dot n_{\rm esc}$",
    "hi": r"$\dot n_{\rm HI}$",
    "dust": r"$\dot n_{\rm dust}$",
    "hei": r"$\dot n_{\rm HeI}$",
    "heii": r"$\dot n_{\rm HeII}$",
}


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
        pe.Normal(),
    ]


def figure_stem() -> str:
    """Output basename, derived from EXCLUDED_SNAPS so it can never disagree
    with what is actually drawn -- fig06c shipped for weeks with a hand-written
    'no074_..._111' name while plotting exactly those snapshots."""
    overlap = sorted(set(EXCLUDED_SNAPS) & set(SNAPS))
    if overlap:
        raise ValueError(
            f"EXCLUDED_SNAPS and SNAPS both contain {overlap} -- the filename "
            "would claim an exclusion the figure does not honour."
        )
    base = "fig01c_global_absorption_channels"
    if not EXCLUDED_SNAPS:
        return base
    return base + "_no" + "_".join(f"{s:03d}" for s in sorted(EXCLUDED_SNAPS))


def available_snaps() -> list[int]:
    pattern = re.compile(rf"ion_(\d{{3}})_{VARIANT}\.hdf5$")
    found: set[int] = set()
    for path in CATALOG_DIR.glob(f"ion_*_{VARIANT}.hdf5"):
        match = pattern.match(path.name)
        if match:
            found.add(int(match.group(1)))
    return [snap for snap in SNAPS if snap in found]


def box_volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    side = box / 1000.0 / h
    if not np.isfinite(side) or side <= 0.0:
        side = 500.0
    return float(side**3)


def compute_snapshot(snap: int) -> dict[str, float | int] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None
    try:
        handle_cm = h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024)
    except OSError as exc:
        print(f"[skip {snap:03d}] cannot open {path.name}: {exc}", flush=True)
        return None

    with handle_cm as handle:
        z = float(handle.attrs["Redshift"])
        volume = box_volume_cmpc3(handle)
        n_total = int(handle["Ndot_int"].shape[0])
        totals = {
            "int": 0.0,
            "esc": 0.0,
            "hi": 0.0,
            "dust": 0.0,
            "hei": 0.0,
            "heii": 0.0,
        }
        n_valid = 0

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
            fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)
            fhi = np.asarray(handle["f_HI"][start:stop], dtype=np.float64)
            fdust = np.asarray(handle["f_abs"][start:stop], dtype=np.float64)
            fhe_i = np.asarray(handle["f_HeI"][start:stop], dtype=np.float64)
            fhe_ii = np.asarray(handle["f_HeII"][start:stop], dtype=np.float64)
            valid = (
                np.isfinite(ndot)
                & (ndot > 0.0)
                & np.isfinite(fesc)
                & np.isfinite(fhi)
                & np.isfinite(fdust)
                & np.isfinite(fhe_i)
                & np.isfinite(fhe_ii)
            )
            if not np.any(valid):
                continue

            ndot = ndot[valid]
            fesc = np.clip(fesc[valid], 0.0, 1.0)
            fhi = np.clip(fhi[valid], 0.0, 1.0)
            fdust = np.clip(fdust[valid], 0.0, 1.0)
            fhe_i = np.clip(fhe_i[valid], 0.0, 1.0)
            fhe_ii = np.clip(fhe_ii[valid], 0.0, 1.0)

            totals["int"] += float(np.sum(ndot))
            totals["esc"] += float(np.sum(ndot * fesc))
            totals["hi"] += float(np.sum(ndot * fhi))
            totals["dust"] += float(np.sum(ndot * fdust))
            totals["hei"] += float(np.sum(ndot * fhe_i))
            totals["heii"] += float(np.sum(ndot * fhe_ii))
            n_valid += int(np.count_nonzero(valid))

    print(f"[snap {snap:03d}] z={z:.2f} N={n_valid:,}", flush=True)
    return {
        "snap": snap,
        "z": z,
        "volume": volume,
        "n_valid": n_valid,
        **{f"total_{key}": value for key, value in totals.items()},
    }


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        return {key: value for key, value in np.load(CACHE).items()}

    rows = [row for snap in available_snaps() if (row := compute_snapshot(snap)) is not None]
    rows.sort(key=lambda row: float(row["z"]))
    payload: dict[str, np.ndarray] = {
        "snap": np.asarray([row["snap"] for row in rows], dtype=np.int32),
        "z": np.asarray([row["z"] for row in rows], dtype=np.float64),
        "volume": np.asarray([row["volume"] for row in rows], dtype=np.float64),
        "n_valid": np.asarray([row["n_valid"] for row in rows], dtype=np.int64),
        "fesc_cloud_factor": np.asarray(F_ESC_CLOUD, dtype=np.float64),
    }
    for key in ("int", "esc", "hi", "dust", "hei", "heii"):
        payload[f"total_{key}"] = np.asarray([row[f"total_{key}"] for row in rows], dtype=np.float64)

    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0.0)


def plot(force: bool = False) -> Path:
    setup_style()
    data = build_cache(force=force)
    order = np.argsort(np.asarray(data["z"], dtype=np.float64))[::-1]
    z = np.asarray(data["z"], dtype=np.float64)[order]
    snap = np.asarray(data["snap"], dtype=np.int32)[order]
    total_int = np.asarray(data["total_int"], dtype=np.float64)[order]
    fracs = {
        key: ratio(np.asarray(data[f"total_{key}"], dtype=np.float64)[order], total_int)
        for key in ("esc", "hi", "dust", "hei", "heii")
    }

    volume = np.asarray(data["volume"], dtype=np.float64)[order]
    rates = {
        key: np.asarray(data[f"total_{key}"], dtype=np.float64)[order] / volume
        for key in ("int", "esc", "hi", "dust", "hei", "heii")
    }
    plot_mask = z >= PLOT_Z_MIN - 1.0e-4
    if not np.any(plot_mask):
        raise RuntimeError(f"No snapshots remain after applying z >= {PLOT_Z_MIN:.2f}.")
    z = z[plot_mask]
    snap = snap[plot_mask]
    total_int = total_int[plot_mask]
    fracs = {key: value[plot_mask] for key, value in fracs.items()}
    volume = volume[plot_mask]
    rates = {key: value[plot_mask] for key, value in rates.items()}

    # Non-uniform redshift axis: positions are spaced by cosmic time, with a
    # mirrored "Time [Gyr]" axis on top. The abscissa is cosmic time itself.
    # 2026-08-11: xlim flipped so redshift now decreases to the LEFT (time
    # runs forward right to left), matching fig01b's convention after its own
    # flip the same day. The 18-June "reverse redshift axis" note described
    # the opposite (now superseded) direction.
    omega_m, omega_l, hubble = read_plot_cosmology(int(snap[0]) if snap.size else None)

    def x_from_z(z_values: np.ndarray | float) -> np.ndarray:
        return cosmic_time_gyr(z_values, omega_m=omega_m, omega_l=omega_l, h=hubble)

    x_plot = x_from_z(z)
    z_major = np.asarray([5, 6, 7, 8, 10, 12, 15], dtype=np.float64)
    z_major = z_major[(z_major >= np.nanmin(z) - 0.18) & (z_major <= np.nanmax(z) + 0.18)]
    x_major = x_from_z(z_major)
    time_min = float(np.nanmin(x_plot))
    time_max = float(np.nanmax(x_plot))
    time_major = np.asarray([0.3, 0.4, 0.6, 0.8, 1.0, 1.2], dtype=np.float64)
    time_major = time_major[(time_major >= time_min - 0.03) & (time_major <= time_max + 0.03)]

    # 2026-08-11: taller than the original 2.8in. The y-label carries the
    # full unit string at the enlarged font and needs the extra height to
    # sit comfortably alongside the panel rather than overrunning it.
    fig, ax_rate = plt.subplots(1, 1, figsize=(3.4, 3.5))
    fig.patch.set_facecolor(FIG_BG)
    ax_rate.set_facecolor(PANEL_BG)
    ax_rate.set_axisbelow(True)
    ax_rate.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)

    stack_keys = ("esc", "hi", "dust", "hei", "heii")

    int_lw = 2.75
    ax_rate.plot(
        x_plot,
        rates["int"],
        color=COLORS["int"],
        lw=int_lw,
        ls="--",
        label=LABELS["int"],
        zorder=3.0,
        path_effects=line_outline(int_lw, extra=1.45),
    )
    for key in stack_keys:
        lw = 3.05
        ax_rate.plot(
            x_plot,
            rates[key],
            color=COLORS[key],
            lw=lw,
            label=LABELS[key],
            zorder=2.0,
            path_effects=line_outline(lw, extra=1.45),
        )
    ax_rate.set_yscale("log")
    ax_rate.set_ylim(*Y_LIMITS)
    ax_rate.set_ylabel(r"$\mathrm{Photon\ Outcomes}\ \ \dot n\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
    ax_rate.set_xlabel("Redshift")
    ax_rate.legend(
        loc="lower left",
        ncol=2,
        columnspacing=0.8,
        handlelength=1.65,
        handletextpad=0.35,
        labelspacing=0.25,
        frameon=False,
    )

    ax_rate.xaxis.set_major_locator(FixedLocator(x_major))
    ax_rate.xaxis.set_major_formatter(FixedFormatter([f"{tick:.0f}" for tick in z_major]))
    # No redshift minor ticks. The abscissa is linear in cosmic time, so evenly
    # spaced minors between two z majors land on no meaningful redshift at all
    # (Aaron, 18 June: "Something is wrong with the redshift minor ticks").
    ax_rate.xaxis.set_minor_locator(NullLocator())
    ax_rate.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax_rate.tick_params(which="both", direction="in", top=False, right=True, color="black", labelcolor="black")
    ax_rate.tick_params(which="major", length=4.4, width=0.95)
    ax_rate.tick_params(which="minor", length=2.4, width=0.75)
    for spine in ax_rate.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.05)
    pad = 0.035 * max(float(np.nanmax(x_plot) - np.nanmin(x_plot)), 1.0e-3)
    ax_rate.set_xlim(float(np.nanmax(x_plot) + pad), float(np.nanmin(x_plot) - pad))

    # The abscissa is already cosmic time in Gyr, so the top axis is the identity.
    sec = ax_rate.secondary_xaxis(
        "top",
        functions=(lambda xx: np.asarray(xx, dtype=np.float64), lambda tt: np.asarray(tt, dtype=np.float64)),
    )
    sec.set_xlabel("Time  [Gyr]", labelpad=3.0)
    sec.set_xticks(time_major)
    sec.set_xticklabels([f"{tick:.1f}" for tick in time_major])
    sec.xaxis.set_minor_locator(MultipleLocator(0.1))
    sec.tick_params(which="both", direction="in", pad=2.0, color="black", labelcolor="black")
    sec.spines["top"].set_color("black")
    sec.spines["top"].set_linewidth(1.05)

    stem = figure_stem()
    out = OUT_DIR / f"{stem}.png"
    fig.subplots_adjust(left=0.185, right=0.965, bottom=0.155, top=0.82)
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out.with_suffix(".pdf"), facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    summary = OUT_DIR / f"{stem}_summary.txt"
    lines = [
        "Resolved LyC photon fate decomposition",
        f"variant {VARIANT}",
        "birth-cloud factor is not included in these resolved fractions or rates",
        f"plotted_z_min {PLOT_Z_MIN:.2f}",
        "snapshots " + " ".join(f"{snap:03d}" for snap in SNAPS),
        "snap z Nvalid frac_fesc frac_fHI frac_fabs_dust frac_fHeI frac_fHeII closure",
    ]
    snap = np.asarray(data["snap"], dtype=np.int32)
    z_all = np.asarray(data["z"], dtype=np.float64)
    n_valid = np.asarray(data["n_valid"], dtype=np.int64)
    totals = {key: np.asarray(data[f"total_{key}"], dtype=np.float64) for key in ("int", "esc", "hi", "dust", "hei", "heii")}
    for i in np.argsort(z_all)[::-1]:
        denom = totals["int"][i]
        vals = [totals[key][i] / denom for key in ("esc", "hi", "dust", "hei", "heii")]
        lines.append(
            f"{snap[i]:03d} {z_all[i]:.8f} {n_valid[i]:d} "
            + " ".join(f"{value:.8f}" for value in vals)
            + f" {sum(vals):.8f}"
        )
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the catalog cache")
    args = parser.parse_args()
    plot(force=args.force)


if __name__ == "__main__":
    main()
