"""Star-age photon histograms with share/rate convention recovery.

stars/Ndot_esc uses TWO conventions within the same catalog:
  rate  : absolute escaped photon rate [photons/s], comparable to Ndot_int
  share : escaped rate divided by the halo's total intrinsic rate, so the
          per-halo sum equals the halo-level f_esc

Discriminate per halo on the magnitude of Ndot_esc/Ndot_int: a rate halo has
this ratio in [0,1] (it is the per-star escape fraction), a share halo has it
around 1e-50.  Shares are rescaled by the halo's own sum of Ndot_int, so the
recovery never touches the halo-level catalog -- this matters because several
production snapshots have a broken stars/gid <-> halo-row mapping while the
offsets and the star arrays themselves remain internally consistent.
"""
import numpy as np
import h5py

AGE_EDGES = np.unique(np.concatenate([np.linspace(0.0, 50.0, 201),
                                      np.array([75., 100., 150., 300., 1000., 5000.])]))
AGE_CENTERS = 0.5 * (AGE_EDGES[:-1] + AGE_EDGES[1:])
SHARE_RATIO_MAX = 1e-20   # max(Ndot_esc)/max(Ndot_int) below this => share


def histograms(path, halo_block=50_000, verbose=False):
    with h5py.File(path, "r", rdcc_nbytes=64 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        st = f["stars"]
        off = st["offset"][:].astype(np.int64)
        n_halo = len(st["gid"])
        hist_int = np.zeros(len(AGE_CENTERS))
        hist_esc = np.zeros(len(AGE_CENTERS))
        n_share = n_rate = 0
        for i0 in range(0, n_halo, halo_block):
            i1 = min(i0 + halo_block, n_halo)
            s0, s1 = int(off[i0]), int(off[i1])
            if s1 <= s0:
                continue
            age = st["age_star"][s0:s1] * 1.0e3
            ni = st["Ndot_int"][s0:s1]
            ne = st["Ndot_esc"][s0:s1]
            loc = off[i0:i1 + 1] - s0
            counts = np.diff(loc)
            nz = counts > 0
            starts = loc[:-1][nz]
            ne0 = np.nan_to_num(ne, nan=0.0)
            ni0 = np.nan_to_num(ni, nan=0.0)
            max_e = np.maximum.reduceat(ne0, starts)
            max_i = np.maximum.reduceat(ni0, starts)
            sum_i = np.add.reduceat(ni0, starts)
            with np.errstate(divide="ignore", invalid="ignore"):
                is_share = (max_e <= 1.0) & (max_e / np.where(max_i > 0, max_i, np.nan) < SHARE_RATIO_MAX)
            is_share = np.nan_to_num(is_share, nan=False).astype(bool)
            n_share += int(is_share.sum())
            n_rate += int((~is_share).sum())
            ne = ne * np.repeat(np.where(is_share, sum_i, 1.0), counts[nz])
            good = np.isfinite(age) & (age >= 0) & np.isfinite(ni) & (ni > 0) & np.isfinite(ne)
            hist_int += np.histogram(age[good], bins=AGE_EDGES, weights=ni[good])[0]
            hist_esc += np.histogram(age[good], bins=AGE_EDGES,
                                     weights=np.clip(ne[good], 0.0, None))[0]
            if verbose and (i0 // halo_block) % 40 == 0:
                print(f"    halos {i1:,}/{n_halo:,}", flush=True)
    return dict(z=z, hist_int=hist_int, hist_esc=hist_esc,
                n_share=n_share, n_rate=n_rate)
