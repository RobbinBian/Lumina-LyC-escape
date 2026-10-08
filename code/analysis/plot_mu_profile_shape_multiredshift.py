#!/usr/bin/env python3
"""Classify mu-profile shapes across merged LyC catalogs.

The merged ion_*_dustfree catalogs contain `mu` and `massive_gid` for the
massive halos with angular escape profiles.  This script reads those arrays,
matches the massive halos back to their halo-level fesc values, classifies the
normalized signed fesc(mu) profile shape, caches the reduced statistics, and makes a
multi-redshift summary figure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import h5py
import matplotlib
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
# 2026-07-25: was Path("/scratch/juno/dal613351/LyC/catalogs") -- another
# user's scratch space that does not exist here, so this script could
# never have produced the committed figure. Pointed at the real catalog
# directory used by every other analysis script.
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE_PATH = CACHE_DIR / "mu_profile_shape_multiredshift_v5_signed_dustfree.npz"
F_ESC_CLOUD = 0.18

N_MU_BINS = 100
MIN_PLOT_N = 100
SHAPES = ("Bowl", "Dome", "Rising", "Falling", "Flat")
SHAPE_COLORS = {
    "Bowl": "#008B8B",
    "Dome": "#C29A24",
    "Rising": "#B93F78",
    "Falling": "#5263B9",
    "Flat": "#7F878D",
}
SHAPE_STYLES = {"Bowl": "-", "Dome": "-", "Rising": "--",
                "Falling": "-.", "Flat": "-"}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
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


def classify_shape(profile_norm: np.ndarray) -> str:
    variation = float(np.nanstd(profile_norm))
    if variation < 0.05:
        return "Flat"

    n_bins = profile_norm.size
    start = float(np.nanmean(profile_norm[: n_bins // 5]))
    end = float(np.nanmean(profile_norm[-n_bins // 5 :]))
    mid = float(np.nanmean(profile_norm[2 * n_bins // 5 : 3 * n_bins // 5]))

    slope = end - start
    curvature = mid - 0.5 * (start + end)

    if abs(curvature) > 0.5 * abs(slope):
        if curvature < -0.05:
            return "Bowl"
        if curvature > 0.05:
            return "Dome"
        return "Bowl" if curvature <= 0 else "Dome"
    return "Rising" if slope > 0 else "Falling"


def quantiles(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    return tuple(np.nanpercentile(values, [16, 50, 84]))


def prepare_profiles(mu, flags, axes):
    mu = np.asarray(mu, dtype=float)
    if mu.ndim != 2 or mu.shape[1] != N_MU_BINS:
        raise ValueError("Expected (N,100) signed-cosine profiles")
    axes = np.asarray(axes, dtype=float)
    axis_ok = np.isin(np.asarray(flags).astype("U"),
                      ["stable_plateau", "no_plateau_fallback", "ok"])
    axis_ok &= np.all(np.isfinite(axes), axis=1) & (np.linalg.norm(axes, axis=1) > 0)
    valid = (axis_ok & np.all(np.isfinite(mu) & (mu >= 0), axis=1)
             & (np.mean(mu, axis=1) > 0))
    profiles = mu[valid]
    return valid, profiles / profiles.mean(axis=1, keepdims=True)


def polar_ratios(profiles):
    u = abs(np.linspace(-.99, .99, N_MU_BINS))
    polar = profiles[:, u > .8].mean(axis=1)
    equatorial = profiles[:, u < .2].mean(axis=1)
    return np.divide(polar, equatorial, out=np.full_like(polar, np.nan),
                     where=equatorial > 0)


def read_selected(dataset, positions):
    # Large HDF5 point selections are slow; gather from contiguous blocks.
    result = np.empty((len(positions),) + dataset.shape[1:], dtype=dataset.dtype)
    blocks = positions // 65536
    for block in np.unique(blocks):
        mask = blocks == block
        start = int(block) * 65536
        result[mask] = dataset[start:start + 65536][positions[mask] - start]
    return result


def matched_halo_values(handle: h5py.File, massive_gid: np.ndarray) -> dict[str, np.ndarray]:
    gid = np.asarray(handle["gid"][:], dtype=np.int64)
    sorted_ids = np.all(gid[1:] > gid[:-1])
    permutation = None if sorted_ids else np.argsort(gid)
    lookup = gid if sorted_ids else gid[permutation]
    positions = np.searchsorted(lookup, massive_gid)
    valid = positions < gid.size
    valid[valid] &= lookup[positions[valid]] == massive_gid[valid]
    positions = positions[valid]
    if permutation is not None:
        positions = permutation[positions]
    order = np.argsort(positions)
    positions = positions[order]
    if len(np.unique(positions)) != len(positions):
        raise ValueError("Duplicate massive halo IDs")
    mass_unit = 1.0e10 / float(handle.attrs["HubbleParam"])
    return {
        "valid": valid, "order": order,
        "fesc": F_ESC_CLOUD * read_selected(handle["f_esc"], positions).astype(float),
        "ndot": read_selected(handle["Ndot_int"], positions).astype(float),
        "mstar": read_selected(handle["M_stars"], positions).astype(float) * mass_unit,
        "mhalo": read_selected(handle["M_200"], positions).astype(float) * mass_unit,
        "flags": read_selected(handle["L_flag"], positions).astype("U"),
        "axes": read_selected(handle["L_hat"], positions).astype(float),
    }


def summarize_classes(labels, fesc, ndot):
    result = {k: [] for k in ["counts", "ndot_shape_sum", "nesc_shape_sum",
                              "fesc_q16", "fesc_q50", "fesc_q84", "fesc_ndot"]}
    for shape in SHAPES:
        mask = labels == shape
        rate, esc = ndot[mask], fesc[mask]
        result["counts"].append(mask.sum())
        result["ndot_shape_sum"].append(rate.sum())
        result["nesc_shape_sum"].append(np.sum(rate * esc))
        for key, value in zip(["fesc_q16", "fesc_q50", "fesc_q84"], quantiles(esc)):
            result[key].append(value)
        result["fesc_ndot"].append(np.sum(rate * esc) / rate.sum()
                                   if rate.sum() > 0 else np.nan)
    result = {k: np.asarray(v) for k, v in result.items()}
    for key, source in [("number_fraction", "counts"),
                        ("ndot_fraction", "ndot_shape_sum"),
                        ("nesc_fraction", "nesc_shape_sum")]:
        total = result[source].sum()
        result[key] = result[source] / total if total > 0 else np.full(len(SHAPES), np.nan)
    return result


def build_cache() -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows, extra = [], {}
    for path in sorted(CATALOG_DIR.glob(f"ion_*_{VARIANT}.hdf5")):
        snap = int(path.stem.split("_")[1])
        if snap > 121:
            continue
        with h5py.File(path, "r") as handle:
            if not all(k in handle for k in ["mu", "massive_gid", "L_flag", "L_hat"]):
                continue
            ids = np.asarray(handle["massive_gid"], dtype=np.int64)
            if not ids.size:
                continue
            values = matched_halo_values(handle, ids)
            ids = ids[values["valid"]][values["order"]]
            mu = np.asarray(handle["mu"], dtype=float)[values["valid"]][values["order"]]
            valid, profiles = prepare_profiles(mu, values["flags"], values["axes"])
            science = (np.isfinite(values["fesc"]) & (values["fesc"] >= 0)
                       & (values["fesc"] <= F_ESC_CLOUD * (1 + 1e-8))
                       & np.isfinite(values["ndot"]) & (values["ndot"] > 0)
                       & np.isfinite(values["mstar"]) & (values["mstar"] >= 10**9.5))
            profiles = profiles[science[valid]]
            keep = valid & science
            fesc, ndot = values["fesc"][keep], values["ndot"][keep]
            labels = np.array([classify_shape(row) for row in profiles])
            rpol = polar_ratios(profiles)
            result = summarize_classes(labels, fesc, ndot)
            result.update(snap=snap, redshift=float(handle.attrs["Redshift"]),
                          n_mu=len(labels), n_available=len(ids),
                          n_profile_axis_valid=int(valid.sum()),
                          catalog_path=str(path),
                          escaped_coverage=(np.sum(fesc*ndot) /
                              np.sum(values["fesc"][science]*values["ndot"][science])
                              if np.sum(values["fesc"][science]*values["ndot"][science]) > 0 else np.nan))
            prefix = f"snap{snap:03d}_"
            extra.update({prefix+"gid": ids[keep], prefix+"labels": labels,
                          prefix+"rpol": rpol, prefix+"fesc": fesc, prefix+"ndot": ndot})
            for key, percentile in [("profile_q16", 16), ("median_profiles", 50), ("profile_q84", 84)]:
                result[key] = np.array([np.percentile(profiles[labels == shape], percentile, axis=0)
                                       if np.any(labels == shape) else np.full(N_MU_BINS, np.nan)
                                       for shape in SHAPES])
            rows.append(result)
            print(f"[read] snap{snap:03d} z={result['redshift']:.3f} "
                  f"valid={len(labels):,}/{len(ids):,} "
                  f"counts={result['counts'].tolist()}", flush=True)
    if not rows:
        raise RuntimeError(f"No valid profiles in {CATALOG_DIR}")
    payload = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    payload["snaps"] = payload.pop("snap")
    payload.update(extra)
    payload.update(cache_version=np.asarray(5), shape_names=np.asarray(SHAPES),
                   mu_centers=np.linspace(-.99, .99, N_MU_BINS),
                   fesc_convention=np.asarray("total"),
                   profile_convention=np.asarray("signed_cosine"))
    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[write] {CACHE_PATH}", flush=True)
    return payload


def load_cache(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE_PATH.exists():
        return build_cache()
    with np.load(CACHE_PATH, allow_pickle=False) as data:
        if int(data["cache_version"]) != 5 or str(data["profile_convention"]) != "signed_cosine":
            raise ValueError("Requires the signed, valid-axis v5 cache")
        return {key: data[key] for key in data.files}


def plot_summary(stats: dict[str, np.ndarray]) -> Path:
    setup_style()
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 11.5, "axes.labelsize": 13,
                         "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                         "legend.fontsize": 10.5})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keep = np.flatnonzero(stats["n_mu"] >= MIN_PLOT_N)
    order = keep[np.argsort(stats["redshift"][keep])]
    z = stats["redshift"][order]
    example = int(np.argmin(abs(stats["redshift"] - 6.99)))
    u = stats["mu_centers"]
    fig = plt.figure(figsize=(249.39119 / 72, 6.0))
    grid = fig.add_gridspec(3, 1, height_ratios=(1, 1, 1.15),
                           left=.23, right=.95, bottom=.095, top=.915, hspace=.40)
    axes = [fig.add_subplot(grid[i]) for i in range(3)]
    ax_share, ax_escape, ax_profile = axes
    colors = [SHAPE_COLORS[s] for s in SHAPES]
    ax_share.stackplot(z, stats["nesc_fraction"][order].T, colors=colors, alpha=.9)
    ax_share.set(ylabel="Escaped Photon Share", ylim=(0, 1))
    handles = [Line2D([], [], color=c, lw=2, ls=SHAPE_STYLES[s], label=s)
               for c, s in zip(colors, SHAPES)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.57, .995),
               ncol=3, columnspacing=.8, handlelength=1, frameon=False)
    for k, color in enumerate(colors):
        enough = stats["counts"][order, k] >= 30
        quantiles = [np.where(enough, stats[key][order, k], np.nan)
                     for key in ("fesc_q16", "fesc_q50", "fesc_q84")]
        ax_escape.fill_between(z, quantiles[0], quantiles[2], color=color, alpha=.12, lw=0)
        ax_escape.plot(z, quantiles[1], color=color, lw=1.3, ls=SHAPE_STYLES[SHAPES[k]])
        ax_profile.fill_between(u, stats["profile_q16"][example, k],
                                stats["profile_q84"][example, k],
                                color=color, alpha=.12, lw=0)
        ax_profile.plot(u, stats["median_profiles"][example, k], color=color,
                        lw=1.3, ls=SHAPE_STYLES[SHAPES[k]])
    populated = stats["counts"][order] >= 30
    escape_low = np.nanmin(np.where(populated, stats["fesc_q16"][order], np.nan))
    escape_pad = .08 * (F_ESC_CLOUD - escape_low)
    ax_escape.set(ylabel=r"Total $f_{\rm esc}$", xlabel=r"Redshift $z$",
                  ylim=(max(0, escape_low - escape_pad), F_ESC_CLOUD + .002))
    for ax in axes[:2]:
        ax.set_xlim(z.max(), z.min())
        ax.set_xticks([8, 7, 6, 5])
    ax_share.tick_params(labelbottom=False)
    ax_profile.axhline(1, color=".4", lw=.7, ls=":")
    low = np.nanmin(stats["profile_q16"][example])
    high = np.nanmax(stats["profile_q84"][example])
    pad = .08 * (high - low)
    ax_profile.set(xlim=(-1, 1), ylim=(max(0, low-pad), high+pad),
                   xlabel=r"$\mu=\cos\theta$",
                   ylabel=r"$f_{\rm esc}(\mu)\ / \ \langle f_{\rm esc}\rangle$")
    ax_profile.set_xticks([-1, -.5, 0, .5, 1])
    ax_profile.axvline(0, color=".5", lw=.6, ls=":")
    ax_profile.text(.04, .96, f"$z={stats['redshift'][example]:.2f}$",
                    transform=ax_profile.transAxes, va="top")
    ax_profile.text(0, -.34, "Negative Pole", transform=ax_profile.transAxes, ha="left", fontsize=9)
    ax_profile.text(.5, -.34, "Equator", transform=ax_profile.transAxes, ha="center", fontsize=9)
    ax_profile.text(1, -.34, "Positive Pole", transform=ax_profile.transAxes, ha="right", fontsize=9)
    for ax in axes:
        ax.grid(alpha=.15, lw=.5)
        ax.tick_params(direction="in", top=True, right=True, pad=2)
        ax.yaxis.labelpad = 3
        ax.xaxis.labelpad = 2
    out = OUT_DIR / "mu_profile_shape_multiredshift.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    plt.close(fig)
    summary = [{key: np.asarray(stats[key][i]).tolist()
                for key in ("snaps", "redshift", "n_mu", "n_available",
                            "escaped_coverage", "counts", "number_fraction",
                            "nesc_fraction", "fesc_q50")} for i in keep]
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[write] {out}", flush=True)
    return out


def restore_archived_summary(*, current: bool = False, force: bool = False) -> Path:
    archive_root = ROOT / "_tmp_unlock_20260628"
    script = archive_root / "code/analysis/plot_mu_profile_shape_multiredshift.py"
    cache = archive_root / "figures/_intermediate_cache/modern_astrophysics_series/mu_profile_shape_multiredshift_v3.npz"
    original = archive_root / "figures/modern_astrophysics_series/mu_profile_shape_multiredshift.pdf"
    spec = importlib.util.spec_from_file_location("archived_mu_profile_plot", script)
    archived = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archived)
    archived.OUT_DIR = OUT_DIR
    if current:
        archived.CATALOG_DIR = CATALOG_DIR
        archived.CACHE_DIR = CACHE_DIR
        cache = CACHE_DIR / "mu_profile_shape_multiredshift_v6_legacy_classes_dtm.npz"
        archived.CACHE_PATH = cache
        archived.matched_halo_values = matched_halo_values
        stats = archived.load_cache(force=force)
        np.testing.assert_array_equal(np.sum(stats["counts"], axis=1), stats["n_mu"])
        for key in ("ndot_fraction", "nesc_fraction"):
            valid = np.all(np.isfinite(stats[key]), axis=1)
            np.testing.assert_allclose(np.sum(stats[key][valid], axis=1), 1.0)
    else:
        with np.load(cache, allow_pickle=False) as data:
            stats = {key: data[key] for key in data.files}
        if int(stats["n_mu"].sum()) != 172037:
            raise ValueError("The requested screenshot uses 172,037 halo-snapshot records")
    stats["mu_centers"] = np.linspace(-.99, .99, N_MU_BINS)
    if current:
        np.savez_compressed(cache, **stats)
    archived_setup_style = archived.setup_style

    def setup_archived_style() -> None:
        archived_setup_style()
        # Match label, tick, and legend sizes in plot_band_resolved_escape.py.
        plt.rcParams.update({
            "axes.labelsize": 13.46,
            "xtick.labelsize": 11.48,
            "ytick.labelsize": 11.48,
            "legend.fontsize": 10.43,
            "savefig.pad_inches": 0.025,
        })

    archived.setup_style = setup_archived_style
    out = archived.plot_summary(
        stats, mu_limits=(-1.0, 1.0),
        fraction_ylabel=r"$\Sigma_{\rm class}\dot N_{\rm int}\ / \ \Sigma_{\rm all}\dot N_{\rm int}$",
    )
    archived.plot_summary(stats, fraction_key="nesc_fraction",
                          fraction_ylabel="Escaped photon share",
                          out_stem="mu_profile_shape_multiredshift_escaped_share",
                          mu_limits=(-1.0, 1.0))
    summary = {"version": "current-legacy-classes" if current else "archived-two-panel-signed-axis", "source_pdf": None if current else str(original),
               "panels": ["intrinsic_photon_share", "normalized_angular_profile"],
               "source_cache": str(cache), "weighting": "intrinsic_photon_rate",
               "profile_coordinate": "signed_cosine", "mu_centers": stats["mu_centers"].tolist(),
               "halo_snapshot_records": int(stats["n_mu"].sum()),
               "redshift": stats["redshift"].tolist(),
               "shape_names": stats["shape_names"].tolist(),
               "ndot_fraction": stats["ndot_fraction"].tolist(),
               "nesc_fraction": stats["nesc_fraction"].tolist()}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[write] {'Current' if current else 'Archived'} statistics with signed-mu axis: {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--version", choices=("current", "archived", "signed"), default="current",
                        help="Recompute the original classes from current catalogs (default), restore the archived figure, or use the later signed-profile analysis")
    args = parser.parse_args()
    if args.version == "current":
        out = restore_archived_summary(current=True, force=args.force)
    elif args.version == "archived":
        if args.force:
            parser.error("--force applies only to --version signed; the archived figure is fixed")
        out = restore_archived_summary()
    else:
        out = plot_summary(load_cache(force=args.force))
        for ext in (".pdf", ".png"):
            source = out.with_suffix(ext)
            alias = out.with_name("mu_profile_shape_multiredshift_escaped_share" + ext)
            shutil.copy2(source, alias)
    if args.sync:
        for stem in (out.stem, "mu_profile_shape_multiredshift_escaped_share"):
            for ext in (".pdf", ".png"):
                source = out.with_name(stem + ext)
                target = ROOT / "text" / "fig" / source.name
                shutil.copy2(source, target)
                print(f"[sync] {target}", flush=True)


if __name__ == "__main__":
    main()
