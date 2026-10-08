#!/usr/bin/env python3
"""
Band-resolved LyC escape statistics from the massive spectral subsample (fig07p).

Splits the 31-bin spectral photon rates at the principal photoionization edges
(HI 13.6 eV, HeI 24.59 eV, HeII 54.42 eV) and traces, as a function of
redshift:
  top    -- total band escape fractions (including the ISM factor)
  bottom -- intrinsic and escaped fractions of photons above 24.6 eV.

The numerical summary also retains the per-band escaped emissivities.
"""

from __future__ import annotations

import sys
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
from matplotlib.ticker import FixedLocator, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-26: snap066 (z=8.00) added. It was absent from this tuple rather
# than cut by a threshold, and comments in other scripts still call it
# "never computed"; its merged catalog is dated 2026-08-25 and checks out
# (10,270,218 rows = 45.5% of the runlist, between 057's 39.4% and 074's
# 49.7% and so on the monotonic trend, no duplicate gids, field set
# identical to 074).
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# Snapshots that reach the plot must clear both cuts below.  Without them the
# figure ran from z=8.90, where only 67 halos have spectra, to z=4.00, and the
# two z<4.75 outputs dropped the HI-band escape fraction from 0.908 to 0.438
# in a single step -- an artefact of the still-incomplete dwarf backfill in
# that branch, not a physical collapse.  Their presence also stretched the
# y-axis over 0.4-1.0 and flattened the real band separation into a smudge.
# Line weights matched to fig01c on the page (3.05 and 2.75 raw there,
# divided by the 1.0432 scale ratio derived in setup_style).
BAND_LW = 3.18
REF_LW = 2.87
# Lowered from 100 so snap057 (68 halos with spectra) is kept: it extends
# the HI rise and the HeII decline without moving the crossover, and its
# band ratios sit on the trend rather than jumping. snap048 stays out with
# only 3 halos, where a weighted mean is meaningless and its values flatten
# every other epoch into a line.
MIN_MASSIVE = 50
Z_PROVISIONAL = 4.75
MIN_N_MASSIVE = 50
F_ESC_CLOUD = 0.18
HI_EDGE = 13.6
HEI_EDGE = 24.59
HEII_EDGE = 54.42

BANDS = (
    ("hi", "H I-ionizing (13.6–24.6 eV)", HI_EDGE, HEI_EDGE, "#009E73"),
    ("hei", "He I-ionizing (24.6–54.4 eV)", HEI_EDGE, HEII_EDGE, "#0072B2"),
    ("heii", "He II-ionizing (>54.4 eV)", HEII_EDGE, np.inf, "#D55E00"),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            # 2026-08-26: type and line weights matched to fig01c
            # (plot_global_absorption_channels.py) on the page. Both figures
            # go in at \columnwidth but their PDFs are 236.04 pt and 246.24 pt
            # wide, so LaTeX scales them by 1.0391 and 0.9961. fig01c's raw
            # sizes are therefore divided by 1.0391/0.9961 = 1.0432 to land at
            # the same rendered size here.
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.41,
            "axes.labelsize": 13.46,
            "xtick.labelsize": 11.48,
            "ytick.labelsize": 11.48,
            "legend.fontsize": 10.43,
            "axes.linewidth": 0.99,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def reduce_snapshot(snap: int) -> dict[str, float] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as handle:
        if "bin_Ndot" not in handle:
            return None
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs.get("HubbleParam", 1.0))
        volume = (float(handle.attrs["BoxSize"]) / 1.0e3 / h) ** 3
        edges = np.asarray(handle["bin_edges_eV"], dtype=np.float64)
        ndot_bin = np.asarray(handle["bin_Ndot"], dtype=np.float64)
        fesc_bin = np.clip(np.asarray(handle["bin_f_esc"], dtype=np.float64), 0.0, None)
    n_massive = ndot_bin.shape[0]
    if n_massive < MIN_N_MASSIVE:
        return None
    ndot_bin = np.where(np.isfinite(ndot_bin), ndot_bin, 0.0)
    fesc_bin = np.where(np.isfinite(fesc_bin), fesc_bin, 0.0)
    esc_bin = ndot_bin * fesc_bin
    row: dict[str, float] = {"z": z, "n_massive": float(n_massive), "volume": volume}
    for key, _, lo, hi, _ in BANDS:
        sel = (edges[:-1] >= lo) & (edges[:-1] < hi)
        row[f"int_{key}"] = float(np.sum(ndot_bin[:, sel]))
        row[f"esc_{key}"] = float(np.sum(esc_bin[:, sel]))
    row["int_tot"] = float(np.sum(ndot_bin))
    row["esc_tot"] = float(np.sum(esc_bin))
    print(
        f"[snap {snap:03d}] z={z:.3f} N={n_massive} "
        f"f_esc(HI band)={row['esc_hi']/row['int_hi']:.4f} "
        f"f_esc(HeI band)={row['esc_hei']/row['int_hei']:.4f} "
        f"f_esc(HeII band)={row['esc_heii']/row['int_heii']:.4f}"
    )
    return row


def main() -> None:
    setup_style()
    rows = [(snap, reduce_snapshot(snap)) for snap in SNAPS]
    rows = [(snap, row) for snap, row in rows if row is not None]
    kept = []
    for snap, row in rows:
        if row["n_massive"] < MIN_MASSIVE:
            print(f"[drop] snap{snap:03d} z={row['z']:.2f}: only "
                  f"{int(row['n_massive'])} halos with spectra", flush=True)
            continue
        if row["z"] < Z_PROVISIONAL - 1.0e-6:
            print(f"[drop] snap{snap:03d} z={row['z']:.2f}: provisional "
                  f"z<{Z_PROVISIONAL} branch", flush=True)
            continue
        kept.append((snap, row))
    rows = kept
    zs = np.array([row["z"] for _, row in rows])

    # Match fig01b/fig15: uniform cosmic-time spacing, labeled in redshift.
    from plot_global_emissivity_overview import cosmic_time_gyr, read_plot_cosmology
    omega_m, omega_l, h = read_plot_cosmology(121)

    def x_from_z(z):
        return -cosmic_time_gyr(z, omega_m=omega_m, omega_l=omega_l, h=h)

    x_plot = x_from_z(zs)

    fig, (ax_f, ax_h) = plt.subplots(
        2, 1, figsize=(3.42, 4.45), sharex=True
    )

    # Use the same total escape convention as the manuscript's other figures.
    for key, label, _, _, color in BANDS:
        f_band = np.array(
            [F_ESC_CLOUD * row[f"esc_{key}"] / row[f"int_{key}"] for _, row in rows]
        )
        ax_f.plot(x_plot, f_band, "-", lw=BAND_LW, color=color, label=label)
    # The "Total" curve is gone: the HI band carries ~81% of the photon
    # budget, so it tracked the HI curve to within the line width and cost a
    # legend entry without adding information.
    ax_f.set_ylabel(r"Band  $f_{\rm esc}$")
    f_min = min(line.get_ydata().min() for line in ax_f.lines)
    f_max = max(line.get_ydata().max() for line in ax_f.lines)
    ax_f.set_ylim(f_min - 0.35 * (f_max - f_min), f_max + 0.05 * (f_max - f_min))
    ax_f.legend(loc="lower left")

    # The hardening itself, which the figure previously left to be inferred
    # by eye from the gap between the top-panel curves.
    hard_int = np.array(
        [(row["int_hei"] + row["int_heii"]) / row["int_tot"] for _, row in rows]
    )
    hard_esc = np.array(
        [(row["esc_hei"] + row["esc_heii"]) / row["esc_tot"] for _, row in rows]
    )
    ax_h.plot(x_plot, 100.0 * hard_int, ":", lw=REF_LW, color="0.35",
              label="Intrinsic")
    ax_h.plot(x_plot, 100.0 * hard_esc, "-", lw=BAND_LW, color="0.1",
              label="Escaped")
    ax_h.set_ylabel(r"Photons above  $24.6\,$eV  [%]")
    # The intrinsic curve runs flat near the bottom of its own range, so the
    # lower-left legend needs room opened underneath it rather than landing
    # on the dotted line.
    _hlo = min(100.0 * hard_int.min(), 100.0 * hard_esc.min())
    _hhi = max(100.0 * hard_int.max(), 100.0 * hard_esc.max())
    ax_h.set_ylim(_hlo - 0.42 * (_hhi - _hlo), _hhi + 0.04 * (_hhi - _hlo))
    ax_h.legend(loc="lower left")

    ax_h.set_xlabel("Redshift")

    z_lo, z_hi = zs.min() - 0.15, zs.max() + 0.15
    z_major = np.arange(np.ceil(z_lo), np.floor(z_hi) + 1.0)
    z_minor = np.arange(np.ceil(2 * z_lo) / 2, z_hi, 0.5)
    z_minor = z_minor[~np.isin(z_minor, z_major)]
    for ax in (ax_f, ax_h):
        ax.set_xlim(x_from_z(z_lo), x_from_z(z_hi))
        ax.set_xticks(x_from_z(z_major), labels=[f"{z:.0f}" for z in z_major])
        ax.xaxis.set_minor_locator(FixedLocator(x_from_z(z_minor)))

    time_axis = ax_f.secondary_xaxis("top", functions=(lambda x: -x, lambda t: -t))
    time_axis.set_xlabel("Time  [Gyr]", labelpad=3.0)
    time_major = np.arange(0.4, 1.21, 0.2)
    time_major = time_major[(time_major >= -x_from_z(z_hi)) &
                            (time_major <= -x_from_z(z_lo))]
    time_axis.set_xticks(time_major, labels=[f"{t:.1f}" for t in time_major])
    time_axis.xaxis.set_minor_locator(MultipleLocator(0.1))
    time_axis.tick_params(which="both", direction="in", pad=2.0)
    ax_f.tick_params(which="both", top=False)

    fig.align_ylabels((ax_f, ax_h))
    fig.tight_layout(pad=0.5)
    fig.subplots_adjust(hspace=0.0)

    summary = OUT_DIR / "fig07p_band_resolved_escape_summary.txt"
    with open(summary, "w") as fh:
        fh.write("snap z n_massive f_hi_total f_hei_total f_heii_total hard_int_pct hard_esc_pct "
                 "esc_emis_hi esc_emis_hei esc_emis_heii\n")
        for snap, row in rows:
            hi_int = 100.0 * (row["int_hei"] + row["int_heii"]) / row["int_tot"]
            hi_esc = 100.0 * (row["esc_hei"] + row["esc_heii"]) / row["esc_tot"]
            fh.write(
                f"{snap} {row['z']:.4f} {int(row['n_massive'])} "
                f"{F_ESC_CLOUD*row['esc_hi']/row['int_hi']:.5f} "
                f"{F_ESC_CLOUD*row['esc_hei']/row['int_hei']:.5f} "
                f"{F_ESC_CLOUD*row['esc_heii']/row['int_heii']:.5f} "
                f"{hi_int:.3f} {hi_esc:.3f} "
                f"{F_ESC_CLOUD*row['esc_hi']/row['volume']:.4e} "
                f"{F_ESC_CLOUD*row['esc_hei']/row['volume']:.4e} "
                f"{F_ESC_CLOUD*row['esc_heii']/row['volume']:.4e}\n"
            )
    print(f"[saved] {summary}")

    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig07p_band_resolved_escape.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
        import shutil
        shutil.copy2(out, ROOT / "text" / "fig" / out.name)
        print(f"[saved, synced] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
