#!/usr/bin/env python3
"""Full/partitioned LOS-averaged HI photoionization-rate map from Lumina RT fields.

This script derives Gamma_HI from AREPO-RT PhotonDensity:
    Gamma_HI = c * sum_i n_gamma_i * sigma_HI_i
and accumulates a volume-weighted 2D LOS average:
    <Gamma_HI>_LOS(x,y) = sum_cells Gamma_HI * V_cell / sum_cells V_cell

Run as a SLURM array with --task-id/--num-tasks to write partial maps, then
run --merge to combine partials and render the PDF.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

try:
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover
    gaussian_filter = None

BASE = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output")
OUT_DIR = Path("/home/yuanbian/project/LyC/figures/projected_maps/gamma_hi_full")

C_CGS = 2.99792458e10
# HI photoionization cross sections [cm^2], matching the local COLT three-bin setup.
SIGMA3 = np.array([2.99466e-18, 5.68179e-19, 7.97294e-20], dtype=np.float64)
SIGMA6 = np.array([SIGMA3[0], SIGMA3[1], SIGMA3[2], SIGMA3[0], SIGMA3[1], SIGMA3[2]], dtype=np.float64)

ZHONGGUOSE_V2 = [
    "#161823", "#424C50", "#6AA1AB", "#815C94",
    "#8B3D57", "#CC7722", "#F2BE45", "#FFFBF0",
]


def snapshot_scalars(snap: int):
    snap_path = BASE / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_path, "r") as f:
        z = float(f["Header"].attrs["Redshift"])
        box_code = float(f["Header"].attrs["BoxSize"])  # ckpc/h
        h = float(f["Parameters"].attrs["HubbleParam"])
        int_scale = float(f["Header"].attrs.get("IntToCoordFactor", box_code / 2**32))
        box = box_code / h / 1000.0  # cMpc
    return z, box, h, int_scale


def field_path(snap: int, field: str) -> Path:
    return BASE / "PartType0" / f"{field}_{snap:03d}.hdf5"


def process_partition(args: argparse.Namespace) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z, box, h, int_scale = snapshot_scalars(args.snap)

    files = {
        field: h5py.File(field_path(args.snap, field), "r")
        for field in ("PhotonDensity", "IntCoordinates", "Masses", "Density")
    }
    try:
        n_total = files["PhotonDensity"]["PhotonDensity"].shape[0]
        task_id = int(args.task_id)
        num_tasks = int(args.num_tasks)
        start = (n_total * task_id) // num_tasks
        end = (n_total * (task_id + 1)) // num_tasks
        print(f"[task {task_id:04d}/{num_tasks}] cells {start:,}:{end:,} of {n_total:,}", flush=True)

        edges = np.linspace(0.0, box, args.npix + 1)
        num = np.zeros((args.npix, args.npix), dtype=np.float64)
        den = np.zeros((args.npix, args.npix), dtype=np.float64)

        t0 = time.time()
        done = 0
        for chunk_start in range(start, end, args.chunk_size):
            chunk_end = min(chunk_start + args.chunk_size, end)
            sl = slice(chunk_start, chunk_end)

            pd = files["PhotonDensity"]["PhotonDensity"][sl].astype(np.float64)
            gamma = C_CGS * (pd @ SIGMA6)
            del pd

            ic = files["IntCoordinates"]["IntCoordinates"][sl].astype(np.float64)
            pos = ic * int_scale / h / 1000.0  # comoving cMpc
            del ic

            mass = files["Masses"]["Masses"][sl].astype(np.float64)
            dens = files["Density"]["Density"][sl].astype(np.float64)
            vol_w = np.divide(mass, dens, out=np.zeros_like(mass), where=dens > 0)
            del mass, dens

            ok = np.isfinite(gamma) & (gamma > 0) & np.isfinite(vol_w) & (vol_w > 0)
            if np.any(ok):
                hnum, _, _ = np.histogram2d(pos[ok, 0], pos[ok, 1], bins=[edges, edges], weights=gamma[ok] * vol_w[ok])
                hden, _, _ = np.histogram2d(pos[ok, 0], pos[ok, 1], bins=[edges, edges], weights=vol_w[ok])
                num += hnum
                den += hden
            done += chunk_end - chunk_start
            if done % (args.progress_every * args.chunk_size) == 0 or chunk_end == end:
                rate = done / max(time.time() - t0, 1e-6)
                remain = (end - start - done) / max(rate, 1e-6)
                print(f"[task {task_id:04d}] {done:,}/{end-start:,} cells, rate={rate:,.0f}/s, eta={remain/60:.1f} min", flush=True)
            del gamma, pos, vol_w, ok

        part_path = OUT_DIR / f"gamma_hi_snap{args.snap:03d}_npix{args.npix}_part{task_id:04d}_of{num_tasks:04d}.npz"
        np.savez_compressed(
            part_path,
            num=num,
            den=den,
            snap=np.asarray(args.snap, dtype=np.int32),
            z=np.asarray(z),
            box=np.asarray(box),
            n_total=np.asarray(n_total, dtype=np.int64),
            start=np.asarray(start, dtype=np.int64),
            end=np.asarray(end, dtype=np.int64),
            sigma6=SIGMA6,
        )
        print(f"[write] {part_path}", flush=True)
        return part_path
    finally:
        for f in files.values():
            f.close()


def merge_partials(args: argparse.Namespace) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pattern = f"gamma_hi_snap{args.snap:03d}_npix{args.npix}_part*_of{args.num_tasks:04d}.npz"
    parts = sorted(OUT_DIR.glob(pattern))
    if len(parts) != args.num_tasks:
        raise RuntimeError(f"Expected {args.num_tasks} partials, found {len(parts)} matching {pattern}")
    print(f"[merge] {len(parts)} partial files", flush=True)

    num = None
    den = None
    z = box = None
    for i, p in enumerate(parts):
        d = np.load(p)
        if num is None:
            num = np.zeros_like(d["num"], dtype=np.float64)
            den = np.zeros_like(d["den"], dtype=np.float64)
            z = float(d["z"])
            box = float(d["box"])
        num += d["num"]
        den += d["den"]
        if (i + 1) % 25 == 0 or i + 1 == len(parts):
            print(f"  merged {i+1}/{len(parts)}", flush=True)

    gamma_map = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    cache_path = OUT_DIR / f"gamma_hi_snap{args.snap:03d}_npix{args.npix}_full_los_average.npz"
    np.savez_compressed(cache_path, gamma_map=gamma_map, num=num, den=den, snap=args.snap, z=z, box=box, sigma6=SIGMA6)
    print(f"[write] {cache_path}", flush=True)

    render_pdf(gamma_map, z, box, args)
    return cache_path


def render_pdf(gamma_map: np.ndarray, z: float, box: float, args: argparse.Namespace) -> Path:
    plot_map = gamma_map.copy()
    if gaussian_filter is not None and args.smooth > 0:
        finite = np.isfinite(plot_map)
        filled = np.where(finite, plot_map, 0.0)
        weight = finite.astype(np.float64)
        sm = gaussian_filter(filled, args.smooth, mode="wrap")
        sw = gaussian_filter(weight, args.smooth, mode="wrap")
        plot_map = np.divide(sm, sw, out=np.full_like(sm, np.nan), where=sw > 0)

    with np.errstate(divide="ignore", invalid="ignore"):
        logg = np.log10(np.where(plot_map > 0, plot_map, np.nan))
    vals = logg[np.isfinite(logg)]
    vmin, vmax = np.nanpercentile(vals, [args.vmin_pct, args.vmax_pct])
    print(f"[render] log10 <Gamma_HI>_LOS range {vmin:.3f} .. {vmax:.3f}", flush=True)

    cmap = LinearSegmentedColormap.from_list("zhongguose_v2_lumina", ZHONGGUOSE_V2, N=256)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.weight": "bold",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(8, 8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    im = ax.imshow(logg.T, origin="lower", extent=[0, box, 0, box], cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="nearest", rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.04, 0.955, rf"$z={z:.2f}$", transform=ax.transAxes,
            ha="left", va="top", color="white", fontsize=20, fontweight="black")

    cax = fig.add_axes([0.075, 0.126, 0.34, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=13, colors="white", length=6, width=2.2, pad=3, direction="in")
    for tick in cb.ax.get_xticklabels():
        tick.set_fontweight("black")
    cb.outline.set_edgecolor("white")
    cb.outline.set_linewidth(2.2)
    cb.set_label(r"$\log_{10}\,\langle\Gamma_{\rm HI}\rangle_{\rm LOS}\ [{\rm s}^{-1}]$",
                 color="white", fontsize=15.5, fontweight="black", labelpad=4)
    cb.ax.xaxis.set_label_position("bottom")
    for sp in cax.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(2.2)

    bar_len = 50.0
    x1 = box * 0.955
    x0 = x1 - bar_len
    y0 = box * 0.105
    ax.plot([x0, x1], [y0, y0], color="white", lw=2.8, solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y0 - box * 0.030, "50 cMpc", ha="center", va="top",
            color="white", fontsize=17, fontweight="black")

    pdf_path = OUT_DIR / f"gamma_hi_snap{args.snap:03d}_npix{args.npix}_full_los_average.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0, facecolor="white")
    plt.close(fig)
    print(f"[write] {pdf_path}", flush=True)
    return pdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap", type=int, default=57)
    parser.add_argument("--npix", type=int, default=1600)
    parser.add_argument("--chunk-size", type=int, default=2_000_000)
    parser.add_argument("--task-id", type=int, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--smooth", type=float, default=1.0)
    parser.add_argument("--vmin-pct", type=float, default=1.0)
    parser.add_argument("--vmax-pct", type=float, default=99.5)
    parser.add_argument("--progress-every", type=int, default=5)
    args = parser.parse_args()

    if args.merge:
        if args.num_tasks is None:
            raise ValueError("--merge requires --num-tasks")
        merge_partials(args)
    else:
        if args.task_id is None or args.num_tasks is None:
            raise ValueError("processing requires --task-id and --num-tasks")
        process_partition(args)


if __name__ == "__main__":
    main()
