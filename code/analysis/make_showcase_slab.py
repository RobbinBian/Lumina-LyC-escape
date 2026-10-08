#!/usr/bin/env python3
"""Build the data cache for the paper's showcase slab figure (Fig. 1).

Streams the split-field PartType0 snapshot data (IntCoordinates, Masses,
HII_Fraction) for one snapshot, selects a thin slab along one axis, and
accumulates 2D maps of gas surface density and HI mass fraction. Then reads
the LyC catalog (+ outside_only group) and deposits the corrected escaped and
intrinsic ionizing photon rates of every slab halo via gid -> Group/GroupPos.

Outputs an .npz cache consumed by plot_showcase_slab.py:
  grid_m      -- Sum of gas mass per pixel            [1e10 Msun/h]
  grid_mHI    -- Sum of gas mass * (1 - x_HII)        [1e10 Msun/h]
  grid_nesc   -- Escaped rate per pixel before the common ISM factor [photons/s]
  grid_nint   -- Intrinsic rate per pixel including outer stars [photons/s]
  meta        -- snap, redshift, boxsize (ckpc/h), z0, depth, axis, npix

The slab is centered on the most massive halo by default. Restartable: partial
accumulators are checkpointed every CHECKPOINT_EVERY chunks.

Usage: python make_showcase_slab.py --snap 111 [--depth-cmpc 20] [--npix 4096]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_simpath  # noqa: E402

HUBBLE = 0.6766
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_DIR = (
    Path(__file__).resolve().parents[2]
    / "figures"
    / "_intermediate_cache"
    / "showcase_slab"
)
CHUNK = 200_000_000
CHECKPOINT_EVERY = 50
UINT32_SCALE = 1.0 / 2.0**32


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--depth-cmpc", type=float, default=20.0)
    p.add_argument("--npix", type=int, default=4096)
    p.add_argument("--axis", type=int, default=2, choices=(0, 1, 2))
    p.add_argument(
        "--center",
        type=float,
        default=None,
        help="slab center along axis in box-size fractions; default: most massive halo",
    )
    p.add_argument("--variant", default="dtm", choices=("dtm", "dustfree"))
    p.add_argument(
        "--window",
        action="append",
        default=[],
        metavar="NAME:CX:CY:SIZE_CMPC:NPIX[:DEPTH_CMPC[:ZC]]",
        help="additional high-resolution window (in-plane center in ckpc/h) "
        "accumulated during the same pass; repeatable. The optional sixth "
        "field gives the window its own, thinner projection depth (must not "
        "exceed --depth-cmpc); default is the slab depth. The optional "
        "seventh field is the window's own depth centre along the slab axis "
        "in ckpc/h; default is the slab centre z0. The window's depth range "
        "must lie inside the slab, since only slab cells are ever read",
    )
    p.add_argument(
        "--cache-tag",
        default=None,
        help="write to showcase_slab_snapNNN_VARIANT_{tag}.npz instead of the "
        "default name, so an existing cache is never overwritten",
    )
    return p.parse_args()


def parse_windows(
    specs: list[str], boxsize: float, global_half: float, z0: float
) -> list[dict]:
    wins = []
    for spec in specs:
        fields = spec.split(":")
        if len(fields) not in (5, 6, 7):
            raise SystemExit(f"bad --window spec {spec!r}")
        name, cx, cy, size_cmpc, npix = fields[:5]
        size = float(size_cmpc) * 1000.0 * HUBBLE  # ckpc/h
        depth = float(fields[5]) * 1000.0 * HUBBLE if len(fields) >= 6 else 2.0 * global_half
        zc = float(fields[6]) if len(fields) == 7 else z0
        # The window's depth range must sit inside the slab, because cells
        # outside |z - z0| < global_half are never read at all.
        dzc = np.mod(zc - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
        if abs(dzc) + 0.5 * depth > global_half * (1.0 + 1e-9):
            raise SystemExit(
                f"window {name}: depth range zc={zc:.1f} +- {0.5 * depth:.1f} ckpc/h "
                f"is not inside the slab z0={z0:.1f} +- {global_half:.1f}"
            )
        wins.append(
            {
                "name": name,
                "cx": float(cx),
                "cy": float(cy),
                "size": size,
                "npix": int(npix),
                "depth": depth,
                "half": 0.5 * depth,
                "zc": zc,
                "edges": np.linspace(0.0, size, int(npix) + 1),
                "m": np.zeros((int(npix), int(npix))),
                "mHI": np.zeros((int(npix), int(npix))),
                "nesc": np.zeros((int(npix), int(npix))),
                "nint": np.zeros((int(npix), int(npix))),
            }
        )
    return wins


def field_path(simpath: Path, field: str, snap: int) -> Path:
    return simpath / "PartType0" / f"{field}_{snap:03d}.hdf5"


def main() -> None:
    args = parse_args()
    snap = args.snap
    simpath = Path(get_simpath(snap))
    tab_path = simpath / f"fof_subhalo_tab_{snap:03d}.hdf5"

    with h5py.File(tab_path, "r") as fh:
        header = dict(fh["Header"].attrs)
        boxsize = float(header["BoxSize"])  # ckpc/h
        redshift = float(header["Redshift"])
        m200 = np.asarray(fh["Group/Group_M_Crit200"])
        gpos_ds = fh["Group/GroupPos"]
        if args.center is None:
            imax = int(np.argmax(m200))
            z0 = float(gpos_ds[imax][args.axis])
            print(
                f"[slab] centered on most massive halo: group {imax}, "
                f"M200={m200[imax]:.3e} (code units), axis{args.axis}={z0:.1f} ckpc/h"
            )
        else:
            z0 = args.center * boxsize
        del m200

    depth = args.depth_cmpc * 1000.0 * HUBBLE  # ckpc/h
    half = 0.5 * depth
    npix = args.npix
    axis = args.axis
    ax_x, ax_y = [a for a in (0, 1, 2) if a != axis]
    scale = boxsize * UINT32_SCALE
    edges = np.linspace(0.0, boxsize, npix + 1)
    wins = parse_windows(args.window, boxsize, half, z0)

    def win_accumulate(win, xs, ys, zs, weights_list, keys):
        # zs is the slab-axis coordinate of the same cells as xs/ys, so a
        # window can apply its own, thinner projection depth about its own
        # centre zc (default z0).
        lx = np.mod(xs - (win["cx"] - 0.5 * win["size"]), boxsize)
        ly = np.mod(ys - (win["cy"] - 0.5 * win["size"]), boxsize)
        dzw = np.mod(zs - win["zc"] + 0.5 * boxsize, boxsize) - 0.5 * boxsize
        m = (lx < win["size"]) & (ly < win["size"]) & (np.abs(dzw) < win["half"])
        if not np.any(m):
            return
        for w, key in zip(weights_list, keys):
            win[key] += np.histogram2d(
                lx[m], ly[m], bins=(win["edges"], win["edges"]), weights=w[m]
            )[0]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.cache_tag:
        tag = f"_{args.cache_tag}"
    else:
        tag = "_windows" if wins else ""
    cache_path = CACHE_DIR / f"showcase_slab_snap{snap:03d}_{args.variant}{tag}.npz"
    part_path = (
        CACHE_DIR / f"showcase_slab_snap{snap:03d}_{args.variant}{tag}.partial.npz"
    )
    if cache_path.exists() and not args.cache_tag:
        raise SystemExit(
            f"{cache_path} already exists; pass --cache-tag to write a new file "
            "rather than overwrite it"
        )

    print(
        f"[slab] snap={snap} z={redshift:.3f} box={boxsize:.0f} ckpc/h "
        f"depth={depth:.0f} ckpc/h ({args.depth_cmpc} cMpc) z0={z0:.0f} npix={npix}"
    )

    # ------------------------------------------------------------------ gas
    fI = h5py.File(field_path(simpath, "IntCoordinates", snap), "r")
    fM = h5py.File(field_path(simpath, "Masses", snap), "r")
    fH = h5py.File(field_path(simpath, "HII_Fraction", snap), "r")
    dsI = fI["IntCoordinates"]
    dsM = fM["Masses"]
    dsH = fH["HII_Fraction"]
    n_tot = dsI.shape[0]
    n_chunks = (n_tot + CHUNK - 1) // CHUNK

    grid_m = np.zeros((npix, npix), dtype=np.float64)
    grid_mHI = np.zeros((npix, npix), dtype=np.float64)
    start_chunk = 0

    if part_path.exists():
        part = np.load(part_path)
        if int(part["n_tot"]) == n_tot and int(part["npix"]) == npix:
            grid_m = part["grid_m"]
            grid_mHI = part["grid_mHI"]
            start_chunk = int(part["next_chunk"])
            for win in wins:
                for key in ("m", "mHI"):
                    pk = f"win_{win['name']}_{key}"
                    if pk in part.files:
                        win[key] = part[pk]
            print(f"[slab] resuming from chunk {start_chunk}/{n_chunks}")

    t0 = time.time()
    n_slab = 0
    for ci in range(start_chunk, n_chunks):
        i0, i1 = ci * CHUNK, min((ci + 1) * CHUNK, n_tot)
        ic = dsI[i0:i1]
        zc = ic[:, axis].astype(np.float64) * scale
        dz = np.mod(zc - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
        sel = np.abs(dz) < half
        nsel = int(sel.sum())
        if nsel:
            xs = ic[sel, ax_x].astype(np.float64) * scale
            ys = ic[sel, ax_y].astype(np.float64) * scale
            mass = dsM[i0:i1][sel].astype(np.float64)
            xhii = np.clip(dsH[i0:i1][sel].astype(np.float64), 0.0, 1.0)
            grid_m += np.histogram2d(xs, ys, bins=(edges, edges), weights=mass)[0]
            grid_mHI += np.histogram2d(
                xs, ys, bins=(edges, edges), weights=mass * (1.0 - xhii)
            )[0]
            for win in wins:
                win_accumulate(
                    win, xs, ys, zc[sel], [mass, mass * (1.0 - xhii)], ["m", "mHI"]
                )
            n_slab += nsel
        if (ci + 1) % 10 == 0 or ci == n_chunks - 1:
            rate = (ci + 1 - start_chunk) / max(time.time() - t0, 1e-9)
            eta_min = (n_chunks - ci - 1) / max(rate, 1e-9) / 60.0
            print(
                f"  [{100.0 * (ci + 1) / n_chunks:5.1f}%] chunk {ci + 1}/{n_chunks} "
                f"slab_cells={n_slab:,} eta={eta_min:.0f} min",
                flush=True,
            )
        if (ci + 1) % CHECKPOINT_EVERY == 0:
            extra = {
                f"win_{w['name']}_{k}": w[k] for w in wins for k in ("m", "mHI")
            }
            np.savez_compressed(
                part_path,
                grid_m=grid_m,
                grid_mHI=grid_mHI,
                next_chunk=ci + 1,
                n_tot=n_tot,
                npix=npix,
                **extra,
            )
    fI.close(), fM.close(), fH.close()
    print(f"[slab] gas pass done: {n_slab:,} cells in slab ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------------------- halos
    grid_nesc = np.zeros((npix, npix), dtype=np.float64)
    grid_nint = np.zeros((npix, npix), dtype=np.float64)
    with h5py.File(tab_path, "r") as fh:
        gpos = np.asarray(fh["Group/GroupPos"], dtype=np.float64)

    cat_path = CATALOG_DIR / f"ion_{snap:03d}_{args.variant}.hdf5"
    n_halo_slab = 0
    win_points: dict[str, list] = {w["name"]: [] for w in wins}
    with h5py.File(cat_path, "r") as cat:
        for grp in (cat, cat.get("outside_only")):
            if grp is None:
                continue
            gid = np.asarray(grp["gid"], dtype=np.int64)
            from showcase_box_means import photon_rates
            nesc, nint = photon_rates(grp)
            m200 = np.asarray(grp["M_200"], dtype=np.float64)
            ok = (gid >= 0) & (gid < gpos.shape[0])
            gid, nesc, nint, m200 = gid[ok], nesc[ok], nint[ok], m200[ok]
            pos = gpos[gid]
            dz = np.mod(pos[:, axis] - z0 + 0.5 * boxsize, boxsize) - 0.5 * boxsize
            sel = np.abs(dz) < half
            n_halo_slab += int(sel.sum())
            grid_nesc += np.histogram2d(
                pos[sel, ax_x], pos[sel, ax_y], bins=(edges, edges), weights=nesc[sel]
            )[0]
            grid_nint += np.histogram2d(
                pos[sel, ax_x], pos[sel, ax_y], bins=(edges, edges), weights=nint[sel]
            )[0]
            for win in wins:
                xs, ys, zs = pos[sel, ax_x], pos[sel, ax_y], pos[sel, axis]
                win_accumulate(
                    win, xs, ys, zs, [nesc[sel], nint[sel]], ["nesc", "nint"]
                )
                lx = np.mod(xs - (win["cx"] - 0.5 * win["size"]), boxsize)
                ly = np.mod(ys - (win["cy"] - 0.5 * win["size"]), boxsize)
                dzw = np.mod(zs - win["zc"] + 0.5 * boxsize, boxsize) - 0.5 * boxsize
                inw = (
                    (lx < win["size"]) & (ly < win["size"]) & (np.abs(dzw) < win["half"])
                )
                if np.any(inw):
                    win_points[win["name"]].append(
                        np.column_stack(
                            [lx[inw], ly[inw], m200[sel][inw],
                             nesc[sel][inw], nint[sel][inw]]
                        )
                    )
    print(f"[slab] halo pass done: {n_halo_slab:,} halos in slab")

    extra: dict[str, np.ndarray] = {}
    for win in wins:
        for key in ("m", "mHI", "nesc", "nint"):
            extra[f"win_{win['name']}_{key}"] = win[key]
        # Entries 5 and 6 are the window's own projection depth and depth
        # centre in ckpc/h; readers of older 4-entry caches should fall back
        # to the global `depth` and `z0`.
        extra[f"win_{win['name']}_meta"] = np.array(
            [win["cx"], win["cy"], win["size"], float(win["npix"]),
             win["depth"], win["zc"]]
        )
        pts = win_points[win["name"]]
        extra[f"win_{win['name']}_halos"] = (
            np.vstack(pts) if pts else np.zeros((0, 5))
        )
    np.savez_compressed(
        cache_path,
        grid_m=grid_m,
        grid_mHI=grid_mHI,
        grid_nesc=grid_nesc,
        grid_nint=grid_nint,
        snap=snap,
        redshift=redshift,
        boxsize=boxsize,
        z0=z0,
        depth=depth,
        axis=axis,
        npix=npix,
        n_slab_cells=n_slab,
        n_slab_halos=n_halo_slab,
        **extra,
    )
    if part_path.exists():
        part_path.unlink()
    print(f"[saved] {cache_path}")


if __name__ == "__main__":
    main()
