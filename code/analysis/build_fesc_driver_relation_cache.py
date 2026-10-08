#!/usr/bin/env python3
"""Build the cache for the f_esc-vs-driver relation figure.

Bins halos by the DRIVER (gas fraction, sSFR) and records the distribution of
f_esc in each driver bin -- the opposite direction from the older driver-map
cache, which binned by f_esc and reported the mean driver value. That older
direction had two problems this one avoids:

  * circularity for any driver derived from the radiative transfer itself
    (l_abs correlates with f_esc at r = 0.82 at fixed M*, so "high-f_esc halos
    have longer l_abs" is close to a restatement of f_esc);
  * wildly unbalanced, redshift-dependent groups (the f_esc < 0.3 group is
    0.4% of the population at z = 8.9 but a large fraction by z = 4.75, so the
    two curves compare different kinds of object at different epochs).

Stellar-mass band is chosen for resolution, not for raw counts: the mass
function peaks near M* ~ 3e6, but one star particle is ~3.1e5 Msun there, so
that peak bin holds ~10 particles. 1e7-1e8 Msun is >= ~30 particles.

Run via SLURM (reads several GB): sbatch fesc_driver_relation.slurm
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import hdf5plugin  # noqa: F401
import h5py

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "fesc_driver_relation_v2_dustfree.npz"

VARIANT = "dustfree"
SNAPS = (36, 48, 57, 74, 80, 92, 97, 121)

MSTAR_LO, MSTAR_HI = 1.0e7, 1.0e8

FGAS_EDGES = np.logspace(-1.8, 0.0, 25)
SSFR_EDGES = np.logspace(-1.0, 1.8, 23)   # Gyr^-1
# 200 bins, not 40: a median read off a 0.025-wide grid lands on discrete
# bin centres and draws the curve as a staircase, which reads as structure
# in the data rather than the binning artefact it is.
FESC_EDGES = np.linspace(0.0, 1.0, 201)

CHUNK = 4_000_000


def build() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int64),
        "fgas_edges": FGAS_EDGES,
        "ssfr_edges": SSFR_EDGES,
        "fesc_edges": FESC_EDGES,
        "mstar_band": np.asarray([MSTAR_LO, MSTAR_HI]),
    }

    for snap in SNAPS:
        cat = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
        if not cat.exists():
            print(f"[skip] {cat} missing", flush=True)
            continue
        h_fgas = np.zeros((FGAS_EDGES.size - 1, FESC_EDGES.size - 1), dtype=np.int64)
        h_ssfr = np.zeros((SSFR_EDGES.size - 1, FESC_EDGES.size - 1), dtype=np.int64)
        n_band = 0

        with h5py.File(cat, "r") as f:
            z = float(f.attrs["Redshift"])
            hub = float(f.attrs["HubbleParam"])
            munit = 1.0e10 / hub
            n = f["f_esc"].shape[0]
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                ms = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * munit
                band = (ms >= MSTAR_LO) & (ms < MSTAR_HI)
                if not np.any(band):
                    continue
                idx = np.flatnonzero(band)
                ms = ms[idx]
                mg = np.asarray(f["M_gas"][start:stop], dtype=np.float64)[idx] * munit
                m2 = np.asarray(f["M_200"][start:stop], dtype=np.float64)[idx] * munit
                fe = np.asarray(f["f_esc"][start:stop], dtype=np.float64)[idx]
                sf = np.asarray(f["SFR_200"][start:stop], dtype=np.float64)[idx]

                good = np.isfinite(fe) & (fe >= 0.0) & (fe <= 1.0)
                n_band += int(good.sum())

                with np.errstate(divide="ignore", invalid="ignore"):
                    fgas = np.where(m2 > 0, mg / m2, np.nan)
                    ssfr = np.where(ms > 0, sf / ms * 1.0e9, np.nan)  # Gyr^-1

                ok = good & np.isfinite(fgas) & (fgas > 0)
                if np.any(ok):
                    h_fgas += np.histogram2d(
                        fgas[ok], fe[ok], bins=[FGAS_EDGES, FESC_EDGES])[0].astype(np.int64)
                ok = good & np.isfinite(ssfr) & (ssfr > 0)
                if np.any(ok):
                    h_ssfr += np.histogram2d(
                        ssfr[ok], fe[ok], bins=[SSFR_EDGES, FESC_EDGES])[0].astype(np.int64)

        payload[f"snap{snap:03d}_z"] = np.asarray(z)
        payload[f"snap{snap:03d}_fgas_hist"] = h_fgas
        payload[f"snap{snap:03d}_ssfr_hist"] = h_ssfr
        print(f"[snap{snap:03d}] z={z:.2f}: {n_band:,} halos in the M* band", flush=True)

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)


if __name__ == "__main__":
    sys.exit(build())
