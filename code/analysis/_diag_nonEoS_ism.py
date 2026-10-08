#!/usr/bin/env python3
"""Is there a resolved, non-EoS interstellar medium at all?

Section 2.4 says f_esc^resolved carries "the galaxy's own diffuse interstellar
medium and the circumgalactic gas". Oliver's point was that the ISM is on the
EoS and therefore transparent. That leaves an open question the text asserts
an answer to: does the simulation actually hold neutral, non-EoS gas at galaxy
radii, or is essentially all the absorption circumgalactic?

Builds COLT ICs for a mass-spanning sample and splits the HI mass inside R200
by SFR (EoS or not) and by radius.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "thesan_python"))
from config import get_simpath, get_groupcat_path  # noqa: E402

SNAP = 121
CAT = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc/ion_{:03d}_dustfree.hdf5"
# galaxy scale versus halo outskirts
R_CUT = 0.15


def main() -> None:
    from pipeline_halo import build_ic_for_halo  # noqa: E402
    import tempfile

    with h5py.File(CAT.format(SNAP), "r") as f:
        gid = np.asarray(f["gid"][:], np.int64)
        m200 = np.asarray(f["M_200"][:], np.float64) * 1e10 / 0.6766
    lg = np.log10(np.maximum(m200, 1))
    targets = []
    for lo, hi in ((9.0, 9.5), (10.0, 10.5), (11.0, 11.5), (12.0, 13.5)):
        m = (lg >= lo) & (lg < hi)
        if m.sum() == 0:
            continue
        idx = np.flatnonzero(m)
        pick = idx[np.argsort(m200[idx])[-3:]] if lo >= 12 else idx[:3]
        for i in pick:
            targets.append((int(gid[i]), float(m200[i])))

    simpath = get_simpath(SNAP)
    tmp = Path(tempfile.mkdtemp(prefix="nonEoS_ic_"))
    print(f"{'gid':>12} {'logM200':>8} {'cells':>7} {'HI_EoS%':>8} "
          f"{'HI_nonEoS_in%':>14} {'HI_nonEoS_out%':>15}", flush=True)
    for g, m in targets:
        try:
            p = build_ic_for_halo(simpath, SNAP, g, str(tmp), 2.0, verbose=False)
        except Exception as e:
            print(f"{g:>12} {np.log10(m):8.2f}  IC build failed: {type(e).__name__}", flush=True)
            continue
        if p is None:
            print(f"{g:>12} {np.log10(m):8.2f}  no IC", flush=True)
            continue
        with h5py.File(p, "r") as h:
            r = np.asarray(h["r"][:], np.float64)
            nH = np.asarray(h["n_H"][:], np.float64)
            xHI = np.asarray(h["x_HI"][:], np.float64)
            sfr = np.asarray(h["SFR"][:], np.float64)
            rbox = float(h.attrs["r_box"])
        rad = np.linalg.norm(r, axis=1) / (rbox / 2.0)   # r_box = 2 R200
        # Arepo refines on cell MASS, so cells are near-equal-mass and HI mass
        # is proportional to sum(x_HI). Summing n_H*x_HI instead would weight by
        # density and systematically favour the small dense cells at the centre.
        hi = xHI
        eos = sfr > 0
        inr = rad < R_CUT
        tot = hi.sum()
        if tot <= 0:
            print(f"{g:>12} {np.log10(m):8.2f}  no HI", flush=True); continue
        # density-weighted version kept alongside, as an upper bound on the centre
        hid = nH * xHI; totd = hid.sum()
        print(f"{g:>12} {np.log10(m):8.2f} {r.shape[0]:>7,} "
              f"{100*hi[eos].sum()/tot:>8.2f} "
              f"{100*hi[~eos & inr].sum()/tot:>14.2f} "
              f"{100*hi[~eos & ~inr].sum()/tot:>15.2f} "
              f"{100*hid[~eos & inr].sum()/totd:>12.2f}", flush=True)
        Path(p).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
