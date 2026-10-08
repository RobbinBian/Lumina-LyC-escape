#!/usr/bin/env python3
"""Is the environmental f_esc effect really about SURROUNDING neutral gas?

The binary in-bubble test failed to explain the z=5.99 spike, but it asked the
wrong question: it checked whether the halo's own 1.56 cMpc cell was more than
half ionized (96.7% of even the underdense tertile's halos pass at z=5.99),
while the residual neutral gas that could matter sits in the surrounding void.

Here the second axis is replaced by a continuous, spatially extended variable:
the mass-weighted neutral fraction within R_XHI of each halo, built from the
ren_320 HII_Fraction and Density fields as
    <x_HI>_R = smooth(rho * (1 - x_HII)) / smooth(rho).

Falsifiable prediction of the residual-neutral-IGM picture: binned in
(M_200, <x_HI>_R) rather than (M_200, Delta_10), ALL redshifts should collapse
onto one relation, and z=5.99 should stop being special -- it would be special
only because that is the one epoch at which Delta_10 correlates strongly with
the surrounding neutral fraction.  If instead the z=5.99 panel still stands
apart at fixed <x_HI>_R, the surrounding neutral gas is not the mechanism.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    F_ESC_CLOUD,
    FESC_EDGES,
    MASS_EDGES,
    VARIANT,
    spherical_tophat_kernel,
    validate_inputs,
    read_group_positions,
)

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_320"
)
# snap -> ren_320 index (z verified via Header/Redshift on both sides)
REN_INDEX = {36: 114, 57: 184, 74: 226, 92: 304, 97: 326, 111: 386, 121: 428}
R_XHI_CMPC = 5.0          # radius over which the surrounding neutral gas is averaged
CAT_CHUNK = 1_000_000
# log10 of the surrounding neutral fraction; -6 collects the fully ionized tail
XHI_EDGES = np.concatenate([[-9.0], np.arange(-6.0, 0.05, 0.15)])


def out_path(snap: int) -> Path:
    return CACHE_DIR / f"env_xhi_plane_snap{snap:03d}_r{R_XHI_CMPC:g}_{VARIANT}.npz"


def smoothed_xhi_field(idx: int, box_ckpc_h: float, h: float) -> tuple[np.ndarray, int, float]:
    """Mass-weighted neutral fraction smoothed on R_XHI_CMPC, as a flat array."""
    from scipy.fft import irfftn, rfftn

    with h5py.File(REN_BASE / f"Density/Density_{idx:03d}.hdf5", "r") as f:
        rho = np.asarray(f["Density"][:], dtype=np.float32)
    with h5py.File(REN_BASE / f"HII_Fraction/HII_Fraction_{idx:03d}.hdf5", "r") as f:
        z_ren = float(f["Header"].attrs["Redshift"])
        xhii = np.asarray(f["HII_Fraction"][:], dtype=np.float32)
    n = rho.shape[0]
    cell = box_ckpc_h / n
    kernel = spherical_tophat_kernel(n, cell, R_XHI_CMPC * 1000.0 * h)
    kf = rfftn(kernel, workers=8)

    def smooth(field: np.ndarray) -> np.ndarray:
        ff = rfftn(field.astype(np.float32, copy=False), workers=8)
        ff *= kf
        return np.maximum(irfftn(ff, s=field.shape, workers=8), 0.0)

    neutral = smooth(rho * (1.0 - xhii))
    total = smooth(rho)
    xhi = np.where(total > 0, neutral / np.maximum(total, 1e-30), np.nan)
    return xhi.reshape(-1).astype(np.float32), n, z_ren


def process_snap(snap: int) -> None:
    out = out_path(snap)
    if out.exists():
        print(f"[skip] snap{snap:03d}: exists", flush=True)
        return
    cat, fof = validate_inputs(snap)
    idx = REN_INDEX[snap]
    print(f"[compute] snap{snap:03d} (ren {idx})", flush=True)

    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z_cat = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box_ckpc_h = float(ff["Header"].attrs["BoxSize"])
        xhi_flat, n_ren, z_ren = smoothed_xhi_field(idx, box_ckpc_h, h)
        if abs(z_cat - z_ren) > 0.02:
            raise RuntimeError(f"snap{snap:03d}: z mismatch {z_cat:.4f} vs {z_ren:.4f}")

        n_m, n_x, n_f = MASS_EDGES.size - 1, XHI_EDGES.size - 1, FESC_EDGES.size - 1
        fesc_hist = np.zeros((n_m, n_x, n_f), dtype=np.float64)
        count = np.zeros((n_m, n_x), dtype=np.float64)
        ndot_esc = np.zeros((n_m, n_x), dtype=np.float64)

        pos_ds = ff["Group/GroupPos"]
        n_total = int(fc["gid"].shape[0])
        for start in range(0, n_total, CAT_CHUNK):
            stop = min(start + CAT_CHUNK, n_total)
            if start and start % (CAT_CHUNK * 10) == 0:
                print(f"  halos: {start:,}/{n_total:,}", flush=True)
            gid = np.asarray(fc["gid"][start:stop], dtype=np.int64)
            mhalo = np.asarray(fc["M_200"][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(fc["Ndot_int"][start:stop], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(
                np.asarray(fc["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0
            )
            base = (
                np.isfinite(mhalo) & (mhalo > 0.0) & np.isfinite(ndot) & (ndot > 0.0)
                & np.isfinite(fesc) & (gid >= 0) & (gid < pos_ds.shape[0])
            )
            if not np.any(base):
                continue
            pos = read_group_positions(pos_ds, gid[base])
            # ren_320 grids are z-fastest (see _env_bubble_membership.py)
            ijk = np.clip(np.floor(pos / (box_ckpc_h / n_ren)).astype(np.int64), 0, n_ren - 1)
            xh = np.asarray(
                xhi_flat[ijk[:, 2] + n_ren * ijk[:, 1] + n_ren * n_ren * ijk[:, 0]],
                dtype=np.float64,
            )
            good = np.isfinite(xh)
            if not np.any(good):
                continue
            logx = np.log10(np.maximum(xh[good], 1e-9))
            logm = np.log10(mhalo[base][good])
            f_g = fesc[base][good]
            nd_g = ndot[base][good]

            mb = np.searchsorted(MASS_EDGES, logm, side="right") - 1
            xb = np.searchsorted(XHI_EDGES, logx, side="right") - 1
            fb = np.clip(
                np.searchsorted(FESC_EDGES, np.clip(f_g, FESC_EDGES[0], FESC_EDGES[-1]), side="right") - 1,
                0, n_f - 1,
            )
            v = (mb >= 0) & (mb < n_m) & (xb >= 0) & (xb < n_x)
            if not np.any(v):
                continue
            flat2 = mb[v] * n_x + xb[v]
            count += np.bincount(flat2, minlength=n_m * n_x).reshape(n_m, n_x)
            ndot_esc += np.bincount(
                flat2, weights=(nd_g * f_g)[v], minlength=n_m * n_x
            ).reshape(n_m, n_x)
            fesc_hist += np.bincount(
                flat2 * n_f + fb[v], minlength=n_m * n_x * n_f
            ).reshape(n_m, n_x, n_f)

    payload = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z_cat, dtype=np.float64),
        "radius_cmpc": np.asarray(R_XHI_CMPC, dtype=np.float64),
        "mass_edges": MASS_EDGES,
        "xhi_edges": XHI_EDGES,
        "fesc_edges": FESC_EDGES,
        "count": count,
        "ndot_esc": ndot_esc,
        "fesc_hist": fesc_hist,
    }
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    print(f"variant={VARIANT}  R_xHI={R_XHI_CMPC} cMpc", flush=True)
    for snap in sorted(REN_INDEX):
        process_snap(snap)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
