#!/usr/bin/env python3
"""Global volume-weighted ionized fraction from Lumina's own RT field.

Aaron asked for the "global volume-weighted reionization history" as a
reference axis. The obvious source, the one-zone Shull+12 integration behind
fig15, is the wrong one: the paper itself (Section reionization_budget)
states that the homogeneous approximation fails at the end of reionization,
driving Q_HII to unity by z ~ 6.0 while the resolved transfer only reaches
median full ionization at z ~ 5.2. Measured here instead, the two disagree
badly in exactly the regime of interest (z = 5.99: 0.83 measured versus 0.97
analytic).

The ren_320 postprocessing grids are uniform Cartesian, so the plain mean of
HII_Fraction over the cube IS the volume-weighted ionized fraction. 429
outputs, ~27 s each to read, so this is run in parallel and cached.
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
    "Flagship_new/postprocessing/ren_320"
)
OUT = (Path(__file__).resolve().parents[2] / "figures" / "_intermediate_cache"
       / "modern_astrophysics_series" / "qhii_volume_weighted_ren320.npz")


def one(path: Path) -> tuple[int, float, float]:
    idx = int(re.search(r"_(\d+)\.hdf5$", path.name).group(1))
    with h5py.File(path, "r") as f:
        z = float(f["Header"].attrs["Redshift"])
        q = float(np.asarray(f["HII_Fraction"][:], dtype=np.float32).mean())
    return idx, z, q


def main() -> None:
    paths = sorted(REN_BASE.glob("HII_Fraction/HII_Fraction_*.hdf5"))
    print(f"[scan] {len(paths)} ren_320 outputs", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for n, r in enumerate(ex.map(one, paths), 1):
            rows.append(r)
            if n % 25 == 0:
                print(f"  {n}/{len(paths)}", flush=True)
    rows.sort(key=lambda r: r[1])
    idx = np.array([r[0] for r in rows], dtype=np.int32)
    z = np.array([r[1] for r in rows], dtype=np.float64)
    q = np.array([r[2] for r in rows], dtype=np.float64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, ren_index=idx, redshift=z, q_hii_volume=q)
    print(f"[write] {OUT}", flush=True)
    for zt in (15.0, 12.0, 10.0, 8.9, 7.5, 6.3, 5.99, 5.73, 5.5, 5.23, 5.0, 4.75):
        print(f"  z={zt:5.2f}  Q_HII={np.interp(zt, z, q):.4f}", flush=True)


if __name__ == "__main__":
    main()
