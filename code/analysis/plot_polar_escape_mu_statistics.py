#!/usr/bin/env python3
"""Population-level polar LyC escape statistics from mu profiles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
ANALYSIS_DIR = ROOT / "code" / "analysis"
for path in (PIPELINE_DIR, ANALYSIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import POOL_BASE  # noqa: E402
from lyc_plot_style import REDSHIFT_TICK_LABELS, REDSHIFT_TICKS, redshift_cmap_norm  # noqa: E402


CATALOG_DIR = Path(POOL_BASE) / "catalogs_newgc"
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
DEFAULT_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
F_ESC_CLOUD = 0.18
N_MU = 50
MSTAR_BIN_EDGES = np.asarray([9.5, 10.0, 10.5, np.inf], dtype=float)
MSTAR_BIN_LABELS = (
    r"$9.5<\log M_\star<10.0$",
    r"$10.0<\log M_\star<10.5$",
    r"$\log M_\star>10.5$",
)
MSTAR_BIN_COLORS = ("#2f9e44", "#d89c27", "#6a3d9a")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.78,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


N_BOOT = 2000
BOOT_SEED = 20260824


def cache_path() -> Path:
    return CACHE_DIR / "polar_escape_mu_statistics_v2_dustfree_all15_lfilt.npz"


def valid_spin_axis(l_flag: np.ndarray) -> np.ndarray:
    """Only halos whose L_hat is a real stellar+cold-gas axis.
    'failed'/'error:*' store (0,0,1), so their mu profiles are folded about an
    arbitrary box axis and must not enter R_pol statistics."""
    out = np.zeros(l_flag.size, dtype=bool)
    for i, flag in enumerate(l_flag):
        txt = flag.decode("utf-8", errors="ignore") if isinstance(flag, bytes) else str(flag)
        out[i] = txt in ("stable_plateau", "no_plateau_fallback", "ok")
    return out


def fold_mu_edge_to_pole(mu: np.ndarray) -> np.ndarray:
    arr = np.asarray(mu, dtype=np.float64)
    south = arr[:, :50]
    north = arr[:, 99:49:-1]
    return 0.5 * (south + north)[:, ::-1]


def match_massive_to_halo(handle: h5py.File) -> tuple[np.ndarray, np.ndarray]:
    gid = np.asarray(handle["gid"][:], dtype=np.int64)
    massive_gid = np.asarray(handle["massive_gid"][:], dtype=np.int64)
    order = np.argsort(gid)
    sorted_gid = gid[order]
    pos = np.searchsorted(sorted_gid, massive_gid)
    valid = pos < sorted_gid.size
    valid[valid] &= sorted_gid[pos[valid]] == massive_gid[valid]
    halo_pos = np.full(massive_gid.size, -1, dtype=np.int64)
    halo_pos[valid] = order[pos[valid]]
    return valid, halo_pos


def weighted_profile(profile: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ok = np.isfinite(weights) & (weights > 0.0) & np.all(np.isfinite(profile), axis=1)
    if not np.any(ok):
        return np.full(profile.shape[1], np.nan, dtype=np.float64)
    return np.average(profile[ok], axis=0, weights=weights[ok])


def weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return np.full(len(qs), np.nan, dtype=np.float64)
    values = values[ok]
    weights = weights[ok]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cdf = np.cumsum(weights) - 0.5 * weights
    cdf /= np.sum(weights)
    return np.interp(qs, cdf, values)


def read_snapshot(snap: int) -> dict[str, np.ndarray | float | int | str]:
    path = catalog_path(snap)
    if not path.exists():
        return {"snap": snap, "status": "missing"}
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        if "mu" not in handle or "massive_gid" not in handle:
            return {"snap": snap, "status": "no_mu"}
        mu = np.asarray(handle["mu"][:], dtype=np.float64)
        if mu.ndim != 2 or mu.shape[1] != 100 or mu.shape[0] == 0:
            return {"snap": snap, "status": "bad_mu_shape"}

        valid, halo_pos = match_massive_to_halo(handle)
        mu = mu[valid]
        halo_pos = halo_pos[valid]
        if mu.size == 0:
            return {"snap": snap, "status": "no_match"}
        order = np.argsort(halo_pos)
        halo_pos = halo_pos[order]
        mu = mu[order]

        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        redshift = float(handle.attrs["Redshift"])
        fesc = np.clip(np.asarray(handle["f_esc"][halo_pos], dtype=np.float64), 0.0, 1.0)
        ndot = np.asarray(handle["Ndot_int"][halo_pos], dtype=np.float64)
        ndot_out = (
            np.clip(np.asarray(handle["Ndot_outside"][halo_pos], dtype=np.float64), 0.0, None)
            if "Ndot_outside" in handle
            else np.zeros_like(ndot)
        )
        mstar = np.asarray(handle["M_stars"][halo_pos], dtype=np.float64) * mass_unit
        log_mstar = np.log10(mstar, out=np.full_like(mstar, np.nan), where=mstar > 0.0)

        l_flag = np.asarray(handle["L_flag"][:])[halo_pos] if "L_flag" in handle else None
        axis_ok = valid_spin_axis(l_flag) if l_flag is not None else np.ones(halo_pos.size, dtype=bool)
        n_axis_bad = int(np.count_nonzero(~axis_ok))

        folded = fold_mu_edge_to_pole(mu)
        mean = np.nanmean(folded, axis=1)
        profile = np.divide(folded, mean[:, None], out=np.full_like(folded, np.nan), where=mean[:, None] > 0.0)
        mu_centers = np.linspace(0.01, 0.99, folded.shape[1])
        polar = np.nanmean(folded[:, mu_centers >= 0.8], axis=1)
        equator = np.nanmean(folded[:, mu_centers <= 0.2], axis=1)
        rpol = np.divide(polar, equator, out=np.full_like(polar, np.nan), where=equator > 0.0)
        weights = F_ESC_CLOUD * (ndot * fesc + ndot_out)
        valid_rows = (
            np.isfinite(rpol) & np.isfinite(weights) & (weights > 0.0)
            & np.isfinite(log_mstar) & axis_ok
        )

        rng = np.random.default_rng(BOOT_SEED + snap)

        profile_all = weighted_profile(profile[valid_rows], weights[valid_rows])
        rpol_q16, rpol_q50, rpol_q84 = weighted_quantile(rpol[valid_rows], weights[valid_rows], (0.16, 0.50, 0.84))

        mass_profiles = []
        mass_rpol = []
        mass_boot_med = []
        mass_n: list[int] = []
        for lo, hi in zip(MSTAR_BIN_EDGES[:-1], MSTAR_BIN_EDGES[1:]):
            mask = valid_rows & (log_mstar >= lo) & (log_mstar < hi)
            mass_profiles.append(weighted_profile(profile[mask], weights[mask]))
            mass_rpol.append(weighted_quantile(rpol[mask], weights[mask], (0.16, 0.50, 0.84)))
            n_bin = int(np.count_nonzero(mask))
            mass_n.append(n_bin)
            if n_bin >= 20:
                rp_bin = rpol[mask]
                w_bin = weights[mask]
                idx = rng.integers(0, n_bin, size=(N_BOOT, n_bin))
                boot_meds = np.array([
                    weighted_quantile(rp_bin[ii], w_bin[ii], (0.50,))[0]
                    for ii in idx
                ])
                mass_boot_med.append(np.percentile(boot_meds, [16.0, 84.0]))
            else:
                mass_boot_med.append(np.array([np.nan, np.nan]))

    n_valid_total = int(np.count_nonzero(valid_rows))
    print(
        f"[read] snap{snap:03d} z={redshift:.3f} N_mu={mu.shape[0]:,} "
        f"N_axis_bad={n_axis_bad:,} N_valid={n_valid_total:,}",
        flush=True,
    )
    return {
        "snap": snap,
        "status": "ok",
        "redshift": redshift,
        "mu_centers": mu_centers,
        "profile_all": profile_all,
        "rpol_q": np.asarray([rpol_q16, rpol_q50, rpol_q84], dtype=np.float64),
        "mass_profiles": np.asarray(mass_profiles, dtype=np.float64),
        "mass_rpol_q": np.asarray(mass_rpol, dtype=np.float64),
        "mass_boot_ci": np.asarray(mass_boot_med, dtype=np.float64),
        "mass_n": np.asarray(mass_n, dtype=np.int64),
        "n_mu": int(mu.shape[0]),
        "n_axis_bad": n_axis_bad,
        "n_valid": n_valid_total,
        "sum_weight": float(np.nansum(weights[valid_rows])),
    }


def build_cache(snaps: list[int], force: bool) -> dict[str, np.ndarray]:
    path = cache_path()
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            cached = tuple(int(x) for x in data["snaps_requested"])
            if cached == tuple(snaps):
                return {key: data[key] for key in data.files}

    rows = [read_snapshot(snap) for snap in snaps]
    ok_rows = [row for row in rows if row["status"] == "ok"]
    if not ok_rows:
        raise RuntimeError("No valid mu-profile snapshots found.")

    payload = {
        "snaps_requested": np.asarray(snaps, dtype=np.int32),
        "snaps": np.asarray([row["snap"] for row in ok_rows], dtype=np.int32),
        "redshift": np.asarray([row["redshift"] for row in ok_rows], dtype=np.float64),
        "mu_centers": np.asarray(ok_rows[0]["mu_centers"], dtype=np.float64),
        "profile_all": np.asarray([row["profile_all"] for row in ok_rows], dtype=np.float64),
        "rpol_q": np.asarray([row["rpol_q"] for row in ok_rows], dtype=np.float64),
        "mass_profiles": np.asarray([row["mass_profiles"] for row in ok_rows], dtype=np.float64),
        "mass_rpol_q": np.asarray([row["mass_rpol_q"] for row in ok_rows], dtype=np.float64),
        "mass_boot_ci": np.asarray([row["mass_boot_ci"] for row in ok_rows], dtype=np.float64),
        "mass_n": np.asarray([row["mass_n"] for row in ok_rows], dtype=np.int64),
        "n_mu": np.asarray([row["n_mu"] for row in ok_rows], dtype=np.int64),
        "n_axis_bad": np.asarray([row["n_axis_bad"] for row in ok_rows], dtype=np.int64),
        "n_valid": np.asarray([row["n_valid"] for row in ok_rows], dtype=np.int64),
        "sum_weight": np.asarray([row["sum_weight"] for row in ok_rows], dtype=np.float64),
        "skipped_snap": np.asarray([row["snap"] for row in rows if row["status"] != "ok"], dtype=np.int32),
        "skipped_status": np.asarray([str(row["status"]) for row in rows if row["status"] != "ok"]),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"[write] {path}", flush=True)
    return payload


MIN_HALOS = 100  # below this the weighted quantiles are not meaningful
# The z < 4.75 outputs come from the Flagship_below_z_4p75 branch, whose dwarf
# population is still being backfilled; they are excluded here for the same
# reason they are excluded from the property-sweep figure.  Keeping them would
# have been actively misleading: the 16-84 width of R_pol shrinks smoothly to
# 0.068 by z=4.75 and then jumps to 0.50 and 0.57 at z=4.50 and 4.00, a
# factor-seven discontinuity between adjacent snapshots that tracks the
# incompleteness, not the physics.
Z_PROVISIONAL = 4.75


def plot(payload: dict[str, np.ndarray]) -> None:
    """Angular escape statistics, split by stellar mass.

    Three things had to change from the earlier single-curve version.

    Snapshots with fewer than MIN_HALOS mapped halos are dropped: z=10.01 had
    three and z=8.90 had 67, and that z=10 point -- the only excursion above
    1.1 anywhere in the old figure, and the apparent basis for a claim of
    polar enhancement -- was the median of three objects.

    The z<4.75 outputs are dropped as provisional (dwarf backfill still
    running, as for the property-sweep figure).  Keeping them would have been
    actively misleading: the width of R_pol falls smoothly to 0.068 by z=4.75
    and then jumps to 0.50 and 0.57 at z=4.50 and 4.00, a factor-seven
    discontinuity between adjacent snapshots that tracks incompleteness.

    And the aggregate curve is replaced by the three stellar-mass bins,
    because averaging over mass hides the one strong trend in the data: at
    every redshift the most massive bin is 2.4-3.4 times more anisotropic
    than the least massive.  The median stays at unity in every bin -- there
    is no preferred direction at any mass -- so the width is the quantity
    carrying the information, and it both rises with mass and falls with
    time (the latter at fixed mass, so it is not a selection effect).
    """
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.asarray(payload["redshift"], dtype=np.float64)
    order = np.argsort(z)
    z = z[order]
    rpol_q = np.asarray(payload["rpol_q"], dtype=np.float64)[order]
    mass_q = np.asarray(payload["mass_rpol_q"], dtype=np.float64)[order]
    mass_ci = np.asarray(payload["mass_boot_ci"], dtype=np.float64)[order]
    mass_n = np.asarray(payload["mass_n"], dtype=np.int64)[order]
    n_valid = np.asarray(payload["n_valid"], dtype=np.int64)[order]

    keep = (n_valid >= MIN_HALOS) & (z >= Z_PROVISIONAL - 1.0e-6)
    for zi, ni, k in zip(z, n_valid, keep):
        if k:
            continue
        why = f"only {ni} mapped halos" if ni < MIN_HALOS else "provisional z<4.75 branch"
        print(f"[drop] z={zi:.2f}: {why}", flush=True)
    z, rpol_q, mass_q, mass_ci, n_valid = (
        z[keep], rpol_q[keep], mass_q[keep], mass_ci[keep], n_valid[keep],
    )
    mass_n = mass_n[keep]
    mass_ok = mass_n >= MIN_HALOS

    fig, (ax_m, ax_w) = plt.subplots(
        2, 1, figsize=(3.42, 3.5), sharex=True,
        gridspec_kw={"height_ratios": (0.72, 1.0), "hspace": 0.0},
    )

    ax_m.axhline(1.0, color="0.45", lw=0.75, ls=":")
    for b, (label, color) in enumerate(zip(MSTAR_BIN_LABELS, MSTAR_BIN_COLORS)):
        med = mass_q[:, b, 1]
        ok = np.isfinite(med) & mass_ok[:, b]
        ci_lo = med - mass_ci[:, b, 0]
        ci_hi = mass_ci[:, b, 1] - med
        ci_lo = np.maximum(ci_lo, 0.0)
        ci_hi = np.maximum(ci_hi, 0.0)
        ax_m.errorbar(z[ok], med[ok], yerr=[ci_lo[ok], ci_hi[ok]],
                      color=color, lw=1.4, marker="o",
                      ms=3.0, elinewidth=1.0, capsize=1.6)
    ax_m.set_ylabel(r"median $R_{\rm pol}$")
    ax_m.set_ylim(0.905, 1.045)

    for b, (label, color) in enumerate(zip(MSTAR_BIN_LABELS, MSTAR_BIN_COLORS)):
        width = mass_q[:, b, 2] - mass_q[:, b, 0]
        ok = np.isfinite(width) & mass_ok[:, b]
        ax_w.plot(z[ok], width[ok], color=color, lw=1.6, marker="o", ms=3.4, label=label)
    ax_w.plot(z, rpol_q[:, 2] - rpol_q[:, 0], color="0.35", lw=1.1, ls="--",
              label="All massive halos")
    ax_w.set_ylabel(r"16--84 width of $R_{\rm pol}$")
    ax_w.set_ylim(0.0, 0.52)
    ax_w.set_xlabel("Redshift")
    ax_w.legend(loc="upper right", fontsize=6.2, handlelength=1.5, labelspacing=0.3,
                borderpad=0.35)

    for ax in (ax_m, ax_w):
        ax.set_xlim(7.75, 4.55)
        ax.xaxis.set_major_locator(mticker.FixedLocator([7, 6, 5]))
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=4.0, width=0.78)
        ax.tick_params(which="minor", length=2.1, width=0.55)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig18_polar_escape_mu_statistics.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[write] {out}", flush=True)
    plt.close(fig)

    print("\nmedian R_pol [boot CI] / 16-84 width, per stellar-mass bin:")
    for i, zi in enumerate(z):
        cells = "  ".join(
            f"{mass_q[i,b,1]:.3f}[{mass_ci[i,b,0]:.3f},{mass_ci[i,b,1]:.3f}]"
            f"/w{mass_q[i,b,2]-mass_q[i,b,0]:.3f}(N{mass_n[i,b]})"
            if mass_ok[i, b] else "        -        "
            for b in range(3)
        )
        print(f"  z={zi:5.2f}   {cells}")


def write_summary(payload: dict[str, np.ndarray]) -> None:
    path = OUT_DIR / "fig18_polar_escape_mu_statistics_summary.txt"
    lines = [
        "Polar escape mu statistics",
        "mu folded to |cos(theta_Lhat)|; |mu|=1 is polar direction",
        "halos with failed L_flag (arbitrary box axis) are excluded",
        "profiles are per-halo normalized then escaped-photon weighted by Ndot_int*fesc+Ndot_outside",
        "R_pol = mean fesc(|mu|>0.8) / mean fesc(|mu|<0.2)",
        "snaps " + " ".join(f"{int(s):03d}" for s in payload["snaps"]),
        "skipped "
        + " ".join(
            f"{int(s):03d}:{status}"
            for s, status in zip(payload.get("skipped_snap", []), payload.get("skipped_status", []))
        ),
        "",
    ]
    for snap, z, n_mu, n_valid, q in zip(
        payload["snaps"],
        payload["redshift"],
        payload["n_mu"],
        payload["n_valid"],
        payload["rpol_q"],
    ):
        lines.append(
            f"snap{int(snap):03d} z {float(z):.6f} n_mu {int(n_mu)} n_valid {int(n_valid)} "
            f"Rpol_q16_q50_q84 {float(q[0]):.6f} {float(q[1]):.6f} {float(q[2]):.6f}"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path}", flush=True)


def read_raw_rpol(snap: int) -> dict[str, np.ndarray | float] | None:
    """Per-halo R_pol, weights, log_mstar with L_flag filtering (no bootstrap)."""
    path = catalog_path(snap)
    if not path.exists():
        return None
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        if "mu" not in handle or "massive_gid" not in handle:
            return None
        mu = np.asarray(handle["mu"][:], dtype=np.float64)
        if mu.ndim != 2 or mu.shape[1] != 100 or mu.shape[0] == 0:
            return None
        valid, halo_pos = match_massive_to_halo(handle)
        mu = mu[valid]
        halo_pos = halo_pos[valid]
        if mu.size == 0:
            return None
        order = np.argsort(halo_pos)
        halo_pos = halo_pos[order]
        mu = mu[order]
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        redshift = float(handle.attrs["Redshift"])
        fesc = np.clip(np.asarray(handle["f_esc"][halo_pos], dtype=np.float64), 0.0, 1.0)
        ndot = np.asarray(handle["Ndot_int"][halo_pos], dtype=np.float64)
        ndot_out = (
            np.clip(np.asarray(handle["Ndot_outside"][halo_pos], dtype=np.float64), 0.0, None)
            if "Ndot_outside" in handle else np.zeros_like(ndot)
        )
        mstar = np.asarray(handle["M_stars"][halo_pos], dtype=np.float64) * mass_unit
        log_mstar = np.log10(mstar, out=np.full_like(mstar, np.nan), where=mstar > 0.0)
        l_flag = np.asarray(handle["L_flag"][:])[halo_pos] if "L_flag" in handle else None
        axis_ok = valid_spin_axis(l_flag) if l_flag is not None else np.ones(halo_pos.size, dtype=bool)
        folded = fold_mu_edge_to_pole(mu)
        mu_centers = np.linspace(0.01, 0.99, folded.shape[1])
        polar_val = np.nanmean(folded[:, mu_centers >= 0.8], axis=1)
        equator_val = np.nanmean(folded[:, mu_centers <= 0.2], axis=1)
        rpol = np.divide(polar_val, equator_val, out=np.full_like(polar_val, np.nan),
                         where=equator_val > 0.0)
        weights = F_ESC_CLOUD * (ndot * fesc + ndot_out)
        ok = (np.isfinite(rpol) & np.isfinite(weights) & (weights > 0.0)
              & np.isfinite(log_mstar) & axis_ok)
    print(f"[raw] snap{snap:03d} z={redshift:.2f} N={np.count_nonzero(ok):,}", flush=True)
    return {"snap": snap, "redshift": redshift, "rpol": rpol[ok],
            "weights": weights[ok], "log_mstar": log_mstar[ok]}


REPR_SNAPS_DIST = (80, 97, 121)
ANISO_LO, ANISO_HI = 0.8, 1.25
KDE_MIN_N = 30


def _gaussian_smooth(y: np.ndarray, sigma: float) -> np.ndarray:
    n = int(4 * sigma) + 1
    x = np.arange(-n, n + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * x ** 2 / sigma ** 2)
    kernel /= kernel.sum()
    return np.convolve(y, kernel, mode="same")


def plot_v2() -> None:
    """R_pol distributions at representative z + anisotropy fraction evolution."""
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- Reading raw R_pol for distribution plot ---", flush=True)
    all_raw: dict[int, dict] = {}
    for snap in DEFAULT_SNAPS:
        d = read_raw_rpol(snap)
        if d is not None and len(d["rpol"]) >= KDE_MIN_N:
            all_raw[snap] = d

    repr_snaps = [s for s in REPR_SNAPS_DIST if s in all_raw]
    if not repr_snaps:
        raise RuntimeError("No valid representative snapshots")
    n_repr = len(repr_snaps)

    fig = plt.figure(figsize=(7.1, 3.5))
    gs = fig.add_gridspec(2, n_repr, height_ratios=(1.0, 0.72),
                          hspace=0.40, wspace=0.10,
                          left=0.08, right=0.97, bottom=0.12, top=0.96)

    # ---- Top row: smoothed log(R_pol) histograms ----
    log_bins = np.linspace(-0.55, 0.55, 56)
    log_centers = 0.5 * (log_bins[:-1] + log_bins[1:])
    axes_kde: list[plt.Axes] = []

    for col, snap in enumerate(repr_snaps):
        ax = fig.add_subplot(gs[0, col])
        axes_kde.append(ax)
        d = all_raw[snap]
        z = d["redshift"]

        for b, (lo, hi) in enumerate(zip(MSTAR_BIN_EDGES[:-1], MSTAR_BIN_EDGES[1:])):
            mask = (d["log_mstar"] >= lo) & (d["log_mstar"] < hi)
            n = int(np.count_nonzero(mask))
            if n < KDE_MIN_N:
                continue
            log_rp = np.log10(np.clip(d["rpol"][mask], 1e-3, 1e3))
            w = d["weights"][mask]
            hist, _ = np.histogram(log_rp, bins=log_bins, weights=w, density=True)
            smooth = _gaussian_smooth(hist, 1.4)
            ax.fill_between(log_centers, smooth, step="mid",
                            color=MSTAR_BIN_COLORS[b], alpha=0.16)
            ax.plot(log_centers, smooth, color=MSTAR_BIN_COLORS[b],
                    lw=1.3, label=(MSTAR_BIN_LABELS[b] + f"  ($N$={n})")
                    if col == 0 else None)

        ax.axvline(0.0, color="0.50", ls=":", lw=0.6)
        ax.text(0.96, 0.92, f"$z = {z:.1f}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.2)
        ax.set_xlim(-0.50, 0.50)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$\log_{10}\,R_{\rm pol}$")
        if col == 0:
            ax.set_ylabel("Weighted density")
        else:
            ax.tick_params(labelleft=False)

    axes_kde[0].legend(loc="upper left", fontsize=5.6, handlelength=1.2,
                       labelspacing=0.28, borderpad=0.25, frameon=False)

    # ---- Bottom row: anisotropy fraction vs redshift ----
    ax_frac = fig.add_subplot(gs[1, :])

    sorted_snaps = sorted(
        (s for s in all_raw if all_raw[s]["redshift"] >= Z_PROVISIONAL - 1e-6),
        key=lambda s: all_raw[s]["redshift"],
    )

    for b, (lo, hi) in enumerate(zip(MSTAR_BIN_EDGES[:-1], MSTAR_BIN_EDGES[1:])):
        z_ok, f_polar, f_equat = [], [], []
        for snap in sorted_snaps:
            d = all_raw[snap]
            mask = (d["log_mstar"] >= lo) & (d["log_mstar"] < hi)
            n = int(np.count_nonzero(mask))
            if n < MIN_HALOS:
                continue
            rp = d["rpol"][mask]
            w = d["weights"][mask]
            tw = np.sum(w)
            f_polar.append(float(np.sum(w[rp > ANISO_HI]) / tw))
            f_equat.append(float(np.sum(w[rp < ANISO_LO]) / tw))
            z_ok.append(d["redshift"])
        if not z_ok:
            continue
        z_arr = np.asarray(z_ok)
        fp = np.asarray(f_polar)
        fe = np.asarray(f_equat)
        ax_frac.plot(z_arr, fp + fe, color=MSTAR_BIN_COLORS[b], lw=1.4,
                     marker="o", ms=3.0, label=MSTAR_BIN_LABELS[b])

    ax_frac.set_xlabel("Redshift")
    ax_frac.set_ylabel(
        r"Photon fraction with"
        "\n"
        r"$R_{\rm pol}\notin[0.8,\,1.25]$",
        fontsize=7.5,
    )
    ax_frac.set_xlim(7.75, 4.55)
    ax_frac.set_ylim(bottom=0)
    ax_frac.xaxis.set_major_locator(mticker.FixedLocator([7, 6, 5]))
    ax_frac.legend(loc="upper right", fontsize=5.8, handlelength=1.3,
                   labelspacing=0.28, borderpad=0.25, frameon=False)

    for ax in axes_kde + [ax_frac]:
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=4.0, width=0.78)
        ax.tick_params(which="minor", length=2.1, width=0.55)

    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig18_polar_escape_mu_statistics.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--legacy", action="store_true",
                        help="Use the old median/width plot instead of the distribution plot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.legacy:
        payload = build_cache(args.snaps, force=args.force)
        plot(payload)
        write_summary(payload)
    else:
        plot_v2()


if __name__ == "__main__":
    main()
