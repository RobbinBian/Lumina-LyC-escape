#!/usr/bin/env python3
"""Read the snapshot gas directly to test the snap097 f_HI dip.

The catalogs say the Ndot-weighted f_HI of logM 8-9 haloes drops at snap097
(0.3311 at snap092, 0.2514 at snap097, 0.2892 at snap102) while the logM
10.5-11 bin runs perfectly monotonic through the same epoch, and the
deviation decays smoothly along the mass axis to exactly zero by logM 10.5.
That shape argues for a physical, mass-selective drop in neutral gas rather
than a corrupt file, but it is inferred from COLT's own output. This checks
the input instead: the mass-weighted neutral fraction of each halo's gas,
straight from PartType0/HII_Fraction, with no radiative transfer involved.

If the snapshot gas shows the same dip at snap097 in low-mass haloes and not
in high-mass ones, the catalogs are reporting the simulation faithfully and
the kink is physics. If the gas is smooth across snapshots, the dip was
introduced somewhere between the snapshot and the catalog.

Gas cells of a FoF group are contiguous, so each halo is one slice read via
GroupOffsetType[:,0] and GroupLenType[:,0].

Usage:
  python verify_gas_neutral_fraction.py --snaps 92 97 102 --n-halo 1500
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path, get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
MASS_BINS = ((8.0, 9.0), (9.0, 10.0), (10.0, 11.0), (11.0, 12.0))


def sample_halos(snap, m_lo, m_hi, n_want, rng):
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5", "r") as f:
        h = f.attrs["HubbleParam"]
        gid = np.asarray(f["gid"], dtype=np.int64)
        m = np.asarray(f["M_200"], dtype=np.float64) * 1e10 / h
    lm = np.log10(np.clip(m, 1.0, None))
    sel = np.flatnonzero((lm >= m_lo) & (lm < m_hi))
    if sel.size == 0:
        return np.array([], dtype=np.int64)
    take = rng.choice(sel, size=min(n_want, sel.size), replace=False)
    return np.sort(gid[take])


def neutral_fraction(snap, gids):
    """Mass-weighted <1 - HII_Fraction> per halo, from the snapshot gas."""
    with h5py.File(get_groupcat_path(snap), "r") as g:
        off = np.asarray(g["Group/GroupOffsetType"][:, 0], dtype=np.int64)
        ln = np.asarray(g["Group/GroupLenType"][:, 0], dtype=np.int64)
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    out = np.full(gids.size, np.nan)
    n_cell = np.zeros(gids.size, dtype=np.int64)
    # Scattered single-halo reads across a 2.14e11-cell dataset are hopeless:
    # 40 haloes did not finish in ten minutes, because each read pays the
    # chunk-decompression cost to recover a few hundred cells. Visiting the
    # haloes in file order keeps the chunk cache useful instead.
    order = np.argsort(off[gids])
    with h5py.File(snap_path, "r", rdcc_nbytes=512 * 1024 * 1024,
                   rdcc_nslots=100003) as s:
        hii = s["PartType0/HII_Fraction"]
        mass = s["PartType0/Masses"]
        n_gas = hii.shape[0]
        for i in order:
            gid = gids[i]
            a, L = int(off[gid]), int(ln[gid])
            if L <= 0 or a >= n_gas:
                continue
            b = min(a + L, n_gas)
            x = np.asarray(hii[a:b], dtype=np.float64)
            w = np.asarray(mass[a:b], dtype=np.float64)
            ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
            if not np.any(ok):
                continue
            out[i] = float(np.sum(w[ok] * (1.0 - x[ok])) / np.sum(w[ok]))
            n_cell[i] = int(np.count_nonzero(ok))
    return out, n_cell


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snaps", nargs="+", type=int, default=[92, 97, 102])
    ap.add_argument("--n-halo", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    print(f"{'logM':>12} " + "".join(f"{f'snap{s:03d}':>22}" for s in a.snaps))
    print(f"{'':>12} " + "".join(f"{'med x_HI   (n, cells)':>22}" for _ in a.snaps))
    for m_lo, m_hi in MASS_BINS:
        row = f"  {m_lo:.1f}-{m_hi:.1f}  "
        for snap in a.snaps:
            rng = np.random.default_rng(a.seed)
            t0 = time.time()
            gids = sample_halos(snap, m_lo, m_hi, a.n_halo, rng)
            if gids.size == 0:
                row += f"{'--':>22}"
                continue
            xhi, ncell = neutral_fraction(snap, gids)
            good = np.isfinite(xhi)
            if not np.any(good):
                row += f"{'no gas':>22}"
                continue
            row += (f"{np.median(xhi[good]):>8.4f} "
                    f"({int(good.sum()):>5,},{int(np.median(ncell[good])):>4})")
            print(f"    [snap{snap:03d} logM {m_lo}-{m_hi}: {good.sum():,} haloes, "
                  f"{time.time()-t0:.0f}s]", flush=True)
        print(row, flush=True)


if __name__ == "__main__":
    main()
