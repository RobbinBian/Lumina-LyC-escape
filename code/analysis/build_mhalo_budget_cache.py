#!/usr/bin/env python3
"""Halo-mass-binned escaped photon budget, on the paper's full definition.

Written for the M_halo companion panel of fig20 (Fig. 12), which needs the
escaped budget binned by halo mass over the same 14 snapshots and under the
same definition as the M_UV panel beside it. None of the existing caches
supplies that combination:

  plot_property_escape_sweep_grid.py  (Fig. 7)
      nesc = F_ESC_CLOUD * Ndot_int * f_esc
      No Ndot_outside, no outside_only group. Captures 84-88% of the budget.
  plot_fig5_fig6_catalog_style.py     (Figs. 9, 10)
      nesc = F_ESC_CLOUD * (f_esc * Ndot_int + Ndot_outside)
      No outside_only group. Captures 87-99%, worst at high z.
      Full histograms stored for 9 snapshots only, and snap086 is absent.
  plot_muv_xiion_observational_axis.py (Figs. 11, 12)
      Everything, but binned by M_UV, not by halo mass.

This script reproduces the third one's budget, binned by M_200. Section 2 of
the paper (the paragraph ending "Global emissivities and photon-budget
figures include both the f_esc^ISM correction and the outside-star
photon-rate correction described above") is the convention being followed,
and "Mass-binned global quantities assign these corrected photon rates to the
host FoF halo mass or stellar mass" is the sentence that makes it apply here.

outside_only/Ndot_esc_corr already carries the cloud factor (verified: the
ratio to Ndot_outside is exactly 0.18 for every row), so it is added as is.

Grid matches Q_LOGMHALO_EDGES in plot_fig5_fig6_catalog_style.py so the
result is directly comparable with Fig. 9's own numbers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
VARIANT = os.environ.get("MHALO_VARIANT", "dustfree")
_TAG = "" if VARIANT == "dustfree" else f"_{VARIANT}"
OUT = (ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
       / f"mhalo_budget_corrected_all14{_TAG}.npz")

SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
LOGM_EDGES = np.arange(7.0, 13.55, 0.025)
F_ESC_CLOUD = 0.18
CHUNK = 4_000_000


def accumulate(snap: int) -> tuple[float, np.ndarray, np.ndarray, dict]:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    hist_int = np.zeros(LOGM_EDGES.size - 1, dtype=np.float64)
    hist_esc = np.zeros(LOGM_EDGES.size - 1, dtype=np.float64)
    parts = {"resolved": 0.0, "outside": 0.0, "outside_only": 0.0}

    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n = int(f["Ndot_int"].shape[0])
        has_out = "Ndot_outside" in f

        for start in range(0, n, CHUNK):
            stop = min(start + CHUNK, n)
            ndot_in = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
            fesc = np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
            if has_out:
                ndot_out = np.clip(
                    np.asarray(f["Ndot_outside"][start:stop], dtype=np.float64), 0.0, None)
            else:
                ndot_out = np.zeros_like(ndot_in)
            mhalo = np.asarray(f["M_200"][start:stop], dtype=np.float64) * mass_unit

            ndot = ndot_in + ndot_out
            esc = F_ESC_CLOUD * (fesc * ndot_in + ndot_out)
            ok = np.isfinite(ndot) & (ndot > 0) & np.isfinite(esc) & np.isfinite(mhalo) & (mhalo > 0)
            if not np.any(ok):
                continue
            logm = np.log10(mhalo[ok])
            hist_int += np.histogram(logm, bins=LOGM_EDGES, weights=ndot[ok])[0]
            hist_esc += np.histogram(logm, bins=LOGM_EDGES, weights=esc[ok])[0]
            parts["resolved"] += float((F_ESC_CLOUD * fesc * ndot_in)[ok].sum())
            parts["outside"] += float((F_ESC_CLOUD * ndot_out)[ok].sum())

        # Halos whose stars all lie beyond R_200. Section 2: "Halos with no
        # stars inside R_200 but with outside sources are included through the
        # same expression with Ndot_int^in = 0."
        if "outside_only" in f:
            g = f["outside_only"]
            m = int(g["Ndot_esc_corr"].shape[0])
            for start in range(0, m, CHUNK):
                stop = min(start + CHUNK, m)
                esc = np.asarray(g["Ndot_esc_corr"][start:stop], dtype=np.float64)
                ndot = np.asarray(g["Ndot_outside"][start:stop], dtype=np.float64)
                mhalo = np.asarray(g["M_200"][start:stop], dtype=np.float64) * mass_unit
                ok = np.isfinite(esc) & np.isfinite(mhalo) & (mhalo > 0) & (esc > 0)
                if not np.any(ok):
                    continue
                logm = np.log10(mhalo[ok])
                hist_int += np.histogram(logm, bins=LOGM_EDGES, weights=ndot[ok])[0]
                hist_esc += np.histogram(logm, bins=LOGM_EDGES, weights=esc[ok])[0]
                parts["outside_only"] += float(esc[ok].sum())

    return z, hist_int, hist_esc, parts


def main() -> None:
    only = [int(a) for a in sys.argv[1:]] or list(SNAPS)
    payload: dict[str, np.ndarray] = {}
    if OUT.exists():
        with np.load(OUT, allow_pickle=False) as d:
            payload = {k: d[k] for k in d.files}
    payload["logm_edges"] = LOGM_EDGES
    payload["fesc_cloud"] = np.asarray(F_ESC_CLOUD)

    for snap in only:
        key = f"snap{snap:03d}"
        if f"{key}_hist_esc" in payload:
            print(f"[skip] {key} already cached", flush=True)
            continue
        print(f"[read] {key}", flush=True)
        z, hi, he, parts = accumulate(snap)
        payload[f"{key}_z"] = np.asarray(z)
        payload[f"{key}_hist_int"] = hi
        payload[f"{key}_hist_esc"] = he
        total = sum(parts.values())
        payload[f"{key}_budget_parts"] = np.asarray(
            [parts["resolved"], parts["outside"], parts["outside_only"]])
        print(f"       z={z:.3f}  resolved {100*parts['resolved']/total:5.1f}%  "
              f"outside {100*parts['outside']/total:5.1f}%  "
              f"outside_only {100*parts['outside_only']/total:5.1f}%", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT, **payload)
        print(f"[cache] updated through {key}", flush=True)

    np.savez_compressed(OUT, **payload)
    print(f"[write] {OUT}", flush=True)


if __name__ == "__main__":
    main()
