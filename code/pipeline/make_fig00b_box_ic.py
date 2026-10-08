#!/usr/bin/env python3
"""Build a COLT IC for a spatial box, for the intermediate-scale fig00b panel.

The per-halo ICs that feed the fig00b zoom panels come from `loadHalo`, which
only returns the FoF group's own gas cells.  That is why those panels stop
being usable past ~150 ckpc: there is no IGM in the file at all, and the outer
Voronoi cells are enormous.  Showing a halo's HII region meeting the neutral
island needs the gas around the halos, not just the gas bound to them.

This builds that: every gas cell inside a box, regardless of group membership.
Selection has to stream the whole snapshot because the cells are only partly
space-ordered (the first ~72% of the file follows a space-filling curve, the
rest is scattered), so there is no index that can be seeked into.

Only the fields COLT's `!projections` module actually needs are read:

  IntCoordinates -> r      cell positions
  Density        -> rho    COLT derives n_H = X rho / m_H itself
  HII_Fraction   -> x_HI

Temperature is handled with `constant_temperature` in the config rather than
by reading InternalEnergy, which saves streaming another 795 GB for a quantity
that does not enter a projection.

Usage:
  python make_fig00b_box_ic.py --snap 111 --half-width-cmpc 6.0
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

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import get_simpath  # noqa: E402

KPC_IN_CM = 3.0856775814913673e21
M_PROTON_G = 1.67262192369e-24
HYDROGEN_MASSFRAC = 0.76

WORK_DIR = Path("/home/yuanbian/orcd/pool/LyC/fig00b_proj")
ICS_DIR = WORK_DIR / "ics"

# The two halos followed in fig00b.  They are 7.36 cMpc apart, so a box that
# holds both, with room for the island boundary around them, is ~12 cMpc.
DEFAULT_GIDS = (340031, 270179)
DEFAULT_HALF_WIDTH_CMPC = 6.0
READ_CHUNK = 50_000_000


def read_cosmology(simpath: Path, snap: int) -> dict:
    with h5py.File(simpath / f"snap_{snap:03d}.hdf5", "r") as f:
        header = dict(f["Header"].attrs)
        params = dict(f["Parameters"].attrs)
    a = float(header["Time"])
    h = float(params["HubbleParam"])
    box_code = float(header["BoxSize"])
    return {
        "a": a,
        "h": h,
        "z": 1.0 / a - 1.0,
        "box_code": box_code,
        "int_scale": float(header.get("IntToCoordFactor", box_code / 2.0**32)),
        "density_to_cgs": float(params["UnitMass_in_g"]) / float(params["UnitLength_in_cm"]) ** 3,
        "Omega0": float(params["Omega0"]),
        "OmegaB": float(params["OmegaBaryon"]),
    }


def box_center_code(simpath: Path, snap: int, gids: tuple[int, ...]) -> np.ndarray:
    """Midpoint of the selected halos, in code units (ckpc/h)."""
    with h5py.File(simpath / f"fof_subhalo_tab_{snap:03d}.hdf5", "r") as f:
        pos = np.stack([np.asarray(f["Group/GroupPos"][int(g)], dtype=np.float64) for g in gids])
    return pos.mean(axis=0)


def field_path(simpath: Path, field: str, snap: int) -> Path:
    return simpath / "PartType0" / f"{field}_{snap:03d}.hdf5"


def select_box(
    simpath: Path,
    snap: int,
    center_code: np.ndarray,
    half_width_code: float,
    cosmo: dict,
) -> dict[str, np.ndarray]:
    """Stream the snapshot and keep every gas cell inside the box."""
    coord_path = field_path(simpath, "IntCoordinates", snap)
    rho_path = field_path(simpath, "Density", snap)
    hii_path = field_path(simpath, "HII_Fraction", snap)
    for p in (coord_path, rho_path, hii_path):
        if not p.exists():
            raise FileNotFoundError(p)

    box_code = cosmo["box_code"]
    int_scale = cosmo["int_scale"]
    # Box bounds in raw uint32 units, so the cut avoids converting every cell.
    lo_int = ((center_code - half_width_code) / int_scale) % (2.0**32)
    hi_int = ((center_code + half_width_code) / int_scale) % (2.0**32)
    wrapped = hi_int < lo_int  # box straddles the periodic edge on this axis

    chunks_r: list[np.ndarray] = []
    chunks_rho: list[np.ndarray] = []
    chunks_hii: list[np.ndarray] = []
    n_kept = 0
    t0 = time.time()

    with h5py.File(coord_path, "r") as fc, h5py.File(rho_path, "r") as fr, h5py.File(hii_path, "r") as fh:
        dc, dr, dh = fc["IntCoordinates"], fr["Density"], fh["HII_Fraction"]
        n_total = int(dc.shape[0])
        print(f"[box] streaming {n_total:,} gas cells", flush=True)
        for start in range(0, n_total, READ_CHUNK):
            stop = min(start + READ_CHUNK, n_total)
            xi = np.asarray(dc[start:stop], dtype=np.uint32)
            keep = np.ones(stop - start, dtype=bool)
            for ax in range(3):
                col = xi[:, ax]
                if wrapped[ax]:
                    keep &= (col >= lo_int[ax]) | (col <= hi_int[ax])
                else:
                    keep &= (col >= lo_int[ax]) & (col <= hi_int[ax])
                if not np.any(keep):
                    break
            n_hit = int(np.count_nonzero(keep))
            if n_hit:
                sel = np.flatnonzero(keep)
                # Positions relative to the box centre, minimal image, code units
                pos = xi[sel].astype(np.float64) * int_scale
                d = pos - center_code[None, :]
                d -= box_code * np.round(d / box_code)
                chunks_r.append(d)
                chunks_rho.append(np.asarray(dr[start:stop], dtype=np.float64)[sel])
                chunks_hii.append(np.asarray(dh[start:stop], dtype=np.float64)[sel])
                n_kept += n_hit
            done = stop / n_total
            elapsed = time.time() - t0
            if (start // READ_CHUNK) % 20 == 0 or stop == n_total:
                eta = elapsed / max(done, 1e-9) - elapsed
                print(
                    f"[box] {done:6.1%}  kept={n_kept:,}  elapsed={elapsed/60:.1f} min  eta={eta/60:.1f} min",
                    flush=True,
                )

    if n_kept == 0:
        raise RuntimeError("No gas cells found inside the requested box.")
    return {
        "d_code": np.concatenate(chunks_r, axis=0),
        "rho_code": np.concatenate(chunks_rho, axis=0),
        "x_HII": np.concatenate(chunks_hii, axis=0),
    }


def write_ic(out_path: Path, sel: dict[str, np.ndarray], cosmo: dict, half_width_code: float) -> None:
    a_over_h = cosmo["a"] / cosmo["h"]
    r_cm = sel["d_code"] * a_over_h * KPC_IN_CM
    rho = sel["rho_code"] * cosmo["density_to_cgs"] / a_over_h**3
    x_HII = np.clip(sel["x_HII"], 0.0, 1.0)
    x_HI = np.clip(1.0 - x_HII, 0.0, 1.0)
    r_box_cm = half_width_code * a_over_h * KPC_IN_CM

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        f.attrs["redshift"] = float(cosmo["z"])
        f.attrs["Omega0"] = float(cosmo["Omega0"])
        f.attrs["OmegaB"] = float(cosmo["OmegaB"])
        f.attrs["h100"] = float(cosmo["h"])
        f.attrs["r_box"] = float(r_box_cm)
        f.attrs["n_cells"] = int(r_cm.shape[0])
        f.create_dataset("r", data=r_cm)
        f["r"].attrs["units"] = b"cm"
        f.create_dataset("rho", data=rho)
        f["rho"].attrs["units"] = b"g/cm^3"
        f.create_dataset("x_HI", data=x_HI)
        f.create_dataset("x_e", data=x_HII)
    print(f"[write] {out_path}  n_cells={r_cm.shape[0]:,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, default=111)
    parser.add_argument("--gids", type=int, nargs="+", default=list(DEFAULT_GIDS))
    parser.add_argument("--half-width-cmpc", type=float, default=DEFAULT_HALF_WIDTH_CMPC)
    parser.add_argument("--tag", type=str, default="island")
    args = parser.parse_args()

    simpath = Path(get_simpath(args.snap))
    cosmo = read_cosmology(simpath, args.snap)
    center = box_center_code(simpath, args.snap, tuple(args.gids))
    half_width_code = args.half_width_cmpc * 1000.0 * cosmo["h"]

    print(
        f"[box] snap{args.snap:03d} z={cosmo['z']:.4f} centre="
        f"{center / 1000.0 / cosmo['h']} cMpc half-width={args.half_width_cmpc} cMpc",
        flush=True,
    )
    sel = select_box(simpath, args.snap, center, half_width_code, cosmo)
    out_path = ICS_DIR / f"snap{args.snap:03d}" / f"colt_{args.snap:03d}_box_{args.tag}.hdf5"
    write_ic(out_path, sel, cosmo, half_width_code)


if __name__ == "__main__":
    main()
