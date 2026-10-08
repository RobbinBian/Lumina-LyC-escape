#!/usr/bin/env python3
"""
Yeh+2023 Figure 8 style photon rates and escape fractions vs galaxy properties.

Top row:
  Median intrinsic (dashed) and birth-cloud scaled escaped (solid) photon
  rates as functions of M_halo, M_stars, and SFR.

Bottom row:
  Median (solid) and mean (dotted) birth-cloud scaled escape fraction using
  the same x-binning.

The escaped quantity is not Kannan et al.'s "effective escape fraction"; it is
the catalog escape fraction multiplied by f_esc^cloud = 0.18.
"""

from __future__ import annotations

import argparse
import os

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize


CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUTDIR = "/home/yuanbian/project/LyC/figures/multi_z"
OUTPATH = os.path.join(OUTDIR, "fig8_style_photon_rate_vs_properties_merged.png")
CACHE_DIR = os.path.join(OUTDIR, "cache_fig8")
CACHE_VERSION = "f018_allmerged_no086_v1"

MERGED_SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
F_ESC_CLOUD = 0.18
CHUNK_SIZE = 50_000
MIN_COUNT = 30

LOGN_EDGES = np.arange(42.0, 57.1, 0.05)
FESC_EDGES = np.linspace(0.0, 0.185, 371)

PROPERTIES = [
    {
        "name": "Mhalo",
        "dataset": "M_200",
        "kind": "mass",
        "edges": np.array([
            8.0, 8.25, 8.5, 8.75, 9.0, 9.25, 9.5, 9.75,
            10.0, 10.25, 10.5, 10.75, 11.0, 11.2, 11.4, 11.6,
            11.8, 12.0, 12.25, 12.5,
        ]),
        "xlabel": r"$M_{\rm halo}\ (M_\odot)$",
    },
    {
        "name": "Mstars",
        "dataset": "M_stars",
        "kind": "mass",
        "edges": np.array([
            5.5, 6.0, 6.5, 7.0, 7.4, 7.8, 8.2, 8.6,
            9.0, 9.3, 9.6, 9.9, 10.2, 10.5, 10.8, 11.1, 11.4,
        ]),
        "xlabel": r"$M_\star\ (M_\odot)$",
    },
    {
        "name": "SFR",
        "dataset": "SFR_200",
        "kind": "linear_positive",
        "edges": np.array([
            -4.0, -3.5, -3.0, -2.5, -2.0, -1.6, -1.2, -0.8,
            -0.4, 0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1,
        ]),
        "xlabel": r"SFR $(M_\odot\,{\rm yr}^{-1})$",
    },
]

REDSHIFT_CMAP = LinearSegmentedColormap.from_list(
    "redshift_fig8",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


def hist_median_from_counts(hist: np.ndarray, edges: np.ndarray) -> np.ndarray:
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = np.full(hist.shape[0], np.nan)
    for i, row in enumerate(hist):
        n = row.sum()
        if n < MIN_COUNT:
            continue
        cdf = np.cumsum(row)
        j = int(np.searchsorted(cdf, 0.5 * n, side="left"))
        j = min(j, len(centers) - 1)
        out[i] = centers[j]
    return out


def linear_limits(values, pad_frac: float = 0.08, floor: float | None = None, ceil: float | None = None) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0.0, 1.0)
    lo = float(arr.min())
    hi = float(arr.max())
    pad = pad_frac * (hi - lo if hi > lo else max(abs(hi), 1.0))
    lo -= pad
    hi += pad
    if floor is not None:
        lo = max(lo, floor)
    if ceil is not None:
        hi = min(hi, ceil)
    if lo >= hi:
        hi = lo + 1.0
    return lo, hi


def log_limits(values, pad_dex: float = 0.25) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return (1.0, 10.0)
    lo = 10.0 ** (np.floor(np.log10(arr.min()) - pad_dex))
    hi = 10.0 ** (np.ceil(np.log10(arr.max()) + pad_dex))
    if lo >= hi:
        hi = lo * 10.0
    return lo, hi


def init_accumulators() -> dict[str, dict[str, np.ndarray]]:
    acc = {}
    for prop in PROPERTIES:
        nbin = len(prop["edges"]) - 1
        acc[prop["name"]] = {
            "hist_int": np.zeros((nbin, len(LOGN_EDGES) - 1), dtype=np.int64),
            "hist_esc": np.zeros((nbin, len(LOGN_EDGES) - 1), dtype=np.int64),
            "hist_fesc": np.zeros((nbin, len(FESC_EDGES) - 1), dtype=np.int64),
            "sum_fesc": np.zeros(nbin, dtype=np.float64),
            "count": np.zeros(nbin, dtype=np.int64),
        }
    return acc


def finalize_stats(snap: int, z: float, acc: dict[str, dict[str, np.ndarray]]) -> dict[str, object]:
    per_prop = {}
    for prop in PROPERTIES:
        a = acc[prop["name"]]
        med_log_int = hist_median_from_counts(a["hist_int"], LOGN_EDGES)
        med_log_esc = hist_median_from_counts(a["hist_esc"], LOGN_EDGES)
        med_fesc = hist_median_from_counts(a["hist_fesc"], FESC_EDGES)
        mean_fesc = np.divide(
            a["sum_fesc"],
            a["count"],
            out=np.full_like(a["sum_fesc"], np.nan, dtype=np.float64),
            where=a["count"] > 0,
        )
        x_centers = 10.0 ** (0.5 * (prop["edges"][:-1] + prop["edges"][1:]))
        per_prop[prop["name"]] = {
            "x": x_centers,
            "count": a["count"].copy(),
            "median_int": 10.0**med_log_int,
            "median_esc": 10.0**med_log_esc,
            "median_fesc": med_fesc,
            "mean_fesc": mean_fesc,
        }
    return {"snap": snap, "z": z, "props": per_prop}


def compute_snapshot_accumulators(
    snap: int,
    start_index: int | None = None,
    end_index: int | None = None,
) -> tuple[float, dict[str, dict[str, np.ndarray]]]:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    print(f"[read] snap{snap:03d}: {path}")
    with h5py.File(path, "r", rdcc_nbytes=16 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = f["Ndot_int"].shape[0]
        start_index = 0 if start_index is None else int(start_index)
        end_index = n_total if end_index is None else min(int(end_index), n_total)

        acc = init_accumulators()

        for start in range(start_index, end_index, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            stop = min(stop, end_index)
            if (start - start_index) and ((start - start_index) % 500_000 == 0):
                print(f"  snap{snap:03d}: {start:,}/{end_index:,}", flush=True)
            ndot = f["Ndot_int"][start:stop]
            fesc_cloud = F_ESC_CLOUD * f["f_esc"][start:stop]
            base = np.isfinite(ndot) & (ndot > 0) & np.isfinite(fesc_cloud)
            if not np.any(base):
                continue
            ndot_base = ndot[base]
            fesc_base = np.clip(fesc_cloud[base], 0.0, F_ESC_CLOUD)
            ndot_esc_base = ndot_base * fesc_base

            for prop in PROPERTIES:
                raw = f[prop["dataset"]][start:stop][base]
                if prop["kind"] == "mass":
                    vals = raw * mass_unit
                else:
                    vals = raw
                valid_x = np.isfinite(vals) & (vals > 0)
                if not np.any(valid_x):
                    continue
                xlog = np.log10(vals[valid_x])
                ndot_x = ndot_base[valid_x]
                fesc_x = fesc_base[valid_x]
                ndot_esc_x = ndot_esc_base[valid_x]

                x_edges = prop["edges"]
                in_range = (xlog >= x_edges[0]) & (xlog < x_edges[-1])
                if not np.any(in_range):
                    continue

                xlog = xlog[in_range]
                log_int = np.log10(ndot_x[in_range])
                ndot_esc_in = ndot_esc_x[in_range]
                fesc_vals = fesc_x[in_range]

                a = acc[prop["name"]]
                a["hist_int"] += np.histogram2d(xlog, log_int, bins=[x_edges, LOGN_EDGES])[0].astype(np.int64)

                positive_esc = ndot_esc_in > 0
                if np.any(positive_esc):
                    log_esc = np.log10(ndot_esc_in[positive_esc])
                    a["hist_esc"] += np.histogram2d(
                        xlog[positive_esc], log_esc, bins=[x_edges, LOGN_EDGES]
                    )[0].astype(np.int64)

                a["hist_fesc"] += np.histogram2d(xlog, fesc_vals, bins=[x_edges, FESC_EDGES])[0].astype(np.int64)
                a["sum_fesc"] += np.histogram(xlog, bins=x_edges, weights=fesc_vals)[0]
                a["count"] += np.histogram(xlog, bins=x_edges)[0].astype(np.int64)

    return z, acc


def read_snapshot_stats(snap: int) -> dict[str, object]:
    z, acc = compute_snapshot_accumulators(snap)
    return finalize_stats(snap, z, acc)


def cache_path(snap: int) -> str:
    return os.path.join(CACHE_DIR, f"fig8_stats_{CACHE_VERSION}_snap{snap:03d}.npz")


def part_cache_path(snap: int, part_index: int, n_parts: int) -> str:
    return os.path.join(CACHE_DIR, f"fig8_raw_{CACHE_VERSION}_snap{snap:03d}_part{part_index:02d}of{n_parts:02d}.npz")


def save_raw_accumulators(
    snap: int,
    z: float,
    acc: dict[str, dict[str, np.ndarray]],
    part_index: int,
    n_parts: int,
) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    payload = {"snap": np.array(snap), "z": np.array(z), "part_index": np.array(part_index), "n_parts": np.array(n_parts)}
    for prop in PROPERTIES:
        name = prop["name"]
        for key, value in acc[name].items():
            payload[f"{name}_{key}"] = np.asarray(value)
    np.savez(part_cache_path(snap, part_index, n_parts), **payload)
    print(f"[cache] wrote {part_cache_path(snap, part_index, n_parts)}")


def combine_raw_parts(snap: int, n_parts: int) -> dict[str, object]:
    acc = init_accumulators()
    z = None
    for part_index in range(n_parts):
        path = part_cache_path(snap, part_index, n_parts)
        print(f"[cache] read {path}")
        with np.load(path) as data:
            z = float(data["z"])
            for prop in PROPERTIES:
                name = prop["name"]
                for key in acc[name]:
                    acc[name][key] += data[f"{name}_{key}"]
    if z is None:
        raise RuntimeError(f"No raw parts found for snap{snap:03d}")
    stats = finalize_stats(snap, z, acc)
    save_snapshot_stats(stats)
    return stats


def save_snapshot_stats(stats: dict[str, object]) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    snap = int(stats["snap"])
    props = stats["props"]
    payload = {"snap": np.array(snap), "z": np.array(float(stats["z"]))}
    for prop in PROPERTIES:
        name = prop["name"]
        d = props[name]
        for key, value in d.items():
            payload[f"{name}_{key}"] = np.asarray(value)
    np.savez(cache_path(snap), **payload)
    print(f"[cache] wrote {cache_path(snap)}")


def load_snapshot_stats(snap: int) -> dict[str, object]:
    path = cache_path(snap)
    with np.load(path) as data:
        props = {}
        for prop in PROPERTIES:
            name = prop["name"]
            props[name] = {
                "x": data[f"{name}_x"],
                "count": data[f"{name}_count"],
                "median_int": data[f"{name}_median_int"],
                "median_esc": data[f"{name}_median_esc"],
                "median_fesc": data[f"{name}_median_fesc"],
                "mean_fesc": data[f"{name}_mean_fesc"],
            }
        return {"snap": int(data["snap"]), "z": float(data["z"]), "props": props}


def get_snapshot_stats(snap: int, rebuild_cache: bool = False) -> dict[str, object]:
    if (not rebuild_cache) and os.path.exists(cache_path(snap)):
        print(f"[cache] read {cache_path(snap)}")
        return load_snapshot_stats(snap)
    stats = read_snapshot_stats(snap)
    save_snapshot_stats(stats)
    return stats


def plot(rebuild_cache: bool = False) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    stats = [get_snapshot_stats(snap, rebuild_cache=rebuild_cache) for snap in MERGED_SNAPS]
    z_values = np.array([s["z"] for s in stats], dtype=float)
    norm = Normalize(vmin=np.nanmin(z_values), vmax=np.nanmax(z_values))

    fig = plt.figure(figsize=(14.2, 7.4))
    gs = fig.add_gridspec(
        3, 3, height_ratios=[0.11, 1.0, 1.0],
        hspace=0.08, wspace=0.06, top=0.88, bottom=0.12, left=0.07, right=0.98
    )
    cax_z = fig.add_subplot(gs[0, :])
    axes_top = [fig.add_subplot(gs[1, i]) for i in range(3)]
    axes_bot = [fig.add_subplot(gs[2, i], sharex=axes_top[i]) for i in range(3)]

    for s in sorted(stats, key=lambda item: float(item["z"])):
        color = REDSHIFT_CMAP(norm(float(s["z"])))
        props = s["props"]
        for j, prop in enumerate(PROPERTIES):
            d = props[prop["name"]]
            ok = d["count"] >= MIN_COUNT
            if not np.any(ok):
                continue
            x = d["x"]
            axes_top[j].plot(x[ok], d["median_esc"][ok], "-", color=color, lw=1.6)
            axes_top[j].plot(x[ok], d["median_int"][ok], "--", color=color, lw=1.35, alpha=0.9)
            axes_bot[j].plot(x[ok], d["median_fesc"][ok], "-", color=color, lw=1.6)
            axes_bot[j].plot(x[ok], d["mean_fesc"][ok], ":", color=color, lw=1.65)

    for j, prop in enumerate(PROPERTIES):
        axes_top[j].set_xscale("log")
        axes_top[j].set_yscale("log")
        axes_bot[j].set_xscale("log")
        axes_bot[j].set_xlabel(prop["xlabel"])
        axes_top[j].tick_params(direction="in", which="both", top=True, right=True)
        axes_bot[j].tick_params(direction="in", which="both", top=True, right=True)
        plt.setp(axes_top[j].get_xticklabels(), visible=False)

    for ax in axes_top[1:] + axes_bot[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)

    axes_top[0].set_ylabel(r"Halo $\dot{N}$ [photons s$^{-1}$]")
    axes_bot[0].set_ylabel(r"Halo $f_{\rm esc}$")

    top_values = []
    fesc_values = []
    for s in stats:
        for prop in PROPERTIES:
            d = s["props"][prop["name"]]
            top_values.extend([d["median_int"], d["median_esc"]])
            fesc_values.extend([d["median_fesc"], d["mean_fesc"]])
    top_ylim = log_limits(top_values)
    fesc_ylim = linear_limits(fesc_values, floor=0.0, ceil=F_ESC_CLOUD)
    for ax in axes_top:
        ax.set_ylim(top_ylim)
    for ax in axes_bot:
        ax.set_ylim(fesc_ylim)
        ax.axhline(F_ESC_CLOUD, color="0.55", ls=":", lw=0.9)

    axes_top[1].plot([], [], "-", color="0.2", lw=1.8, label="Escaped")
    axes_top[1].plot([], [], "--", color="0.2", lw=1.8, label="Intrinsic")
    axes_top[1].legend(loc="lower right", frameon=False)

    axes_bot[1].plot([], [], "-", color="0.2", lw=1.8, label="Median")
    axes_bot[1].plot([], [], ":", color="0.2", lw=1.8, label="Mean")
    axes_bot[1].legend(loc="lower right", frameon=False)

    sm_z = ScalarMappable(norm=norm, cmap=REDSHIFT_CMAP)
    fig.colorbar(sm_z, cax=cax_z, orientation="horizontal")
    cax_z.xaxis.set_ticks_position("top")
    cax_z.set_title("Redshift", pad=10)

    fig.savefig(OUTPATH, dpi=220)
    plt.close(fig)
    print(f"[done] wrote {OUTPATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap-only", type=int, default=None, help="Build cache for one snapshot and exit.")
    parser.add_argument("--snap-part", type=int, default=None, help="Build a raw partial cache for one snapshot.")
    parser.add_argument("--part-index", type=int, default=None, help="Zero-based part index for --snap-part.")
    parser.add_argument("--n-parts", type=int, default=None, help="Total number of parts for --snap-part/--combine-snap.")
    parser.add_argument("--combine-snap", type=int, default=None, help="Combine raw parts into the final cache for one snapshot.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Ignore existing cache files.")
    args = parser.parse_args()

    if args.snap_part is not None:
        if args.part_index is None or args.n_parts is None:
            raise SystemExit("--snap-part requires --part-index and --n-parts")
        path = os.path.join(CATALOG_DIR, f"ion_{args.snap_part:03d}_dtm.hdf5")
        with h5py.File(path, "r") as f:
            n_total = f["Ndot_int"].shape[0]
        bounds = np.linspace(0, n_total, args.n_parts + 1, dtype=np.int64)
        z, acc = compute_snapshot_accumulators(
            args.snap_part,
            start_index=int(bounds[args.part_index]),
            end_index=int(bounds[args.part_index + 1]),
        )
        save_raw_accumulators(args.snap_part, z, acc, args.part_index, args.n_parts)
        return

    if args.combine_snap is not None:
        if args.n_parts is None:
            raise SystemExit("--combine-snap requires --n-parts")
        combine_raw_parts(args.combine_snap, args.n_parts)
        return

    if args.snap_only is not None:
        stats = read_snapshot_stats(args.snap_only)
        save_snapshot_stats(stats)
        return

    plot(rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    main()
