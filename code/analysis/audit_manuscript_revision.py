"""Record manuscript numbers from the current reductions and massive membership."""
from pathlib import Path
import json

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "figures/_intermediate_cache/modern_astrophysics_series"
CATALOG = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")


def main():
    source = CACHE / "global_emissivity_overview_no086_parttype4mstar_v7_thesanbins_dustfree.npz"
    with np.load(source, allow_pickle=False) as d:
        stats = {key: d[key] for key in d.files}
    rows = {}
    for i, snap in enumerate(stats["snap"]):
        rows[int(snap)] = dict(
            z=float(stats["z"][i]), n=int(stats["n_valid"][i]),
            ndot_int=float(stats["total_int"][i] / stats["volume"][i]),
            ndot_esc=float(stats["total_esc"][i] / stats["volume"][i]),
            fesc=float(stats["total_esc"][i] / stats["total_int"][i]),
            halo_escaped_shares=(stats["mhalo_esc"][i] / stats["total_esc"][i]).tolist(),
            stellar_escaped_shares=(stats["mstar_esc"][i] / stats["total_esc"][i]).tolist(),
        )
    early = int(np.flatnonzero(stats["snap"] == 36)[0])
    late = int(np.flatnonzero(stats["snap"] == 121)[0])
    # Include the unbinned (non-positive M200) population in the same counterfactual.
    int_bins = np.column_stack([stats["mhalo_int"], stats["total_int"] - stats["mhalo_int"].sum(axis=1)])
    esc_bins = np.column_stack([stats["mhalo_esc"], stats["total_esc"] - stats["mhalo_esc"].sum(axis=1)])
    fixed_mix_all = np.sum(int_bins[early] / stats["total_int"][early] * esc_bins[late] / int_bins[late])
    fixed_mix = np.sum(stats["mhalo_int"][early] / stats["mhalo_int"][early].sum()
                       * stats["mhalo_esc"][late] / stats["mhalo_int"][late])
    coverage = {}
    for snap in (80, 97, 121):
        i = int(np.flatnonzero(stats["snap"] == snap)[0])
        inside = corrected = threshold = 0.0
        found = 0
        with h5py.File(CATALOG / f"ion_{snap:03d}_dustfree.hdf5") as f:
            ids = np.sort(f["massive_gid"][:])
            assert np.unique(ids).size == ids.size
            n = len(f["gid"])
            for start in range(0, n, 1_000_000):
                sl = slice(start, min(start + 1_000_000, n))
                gid = f["gid"][sl]
                pos = np.searchsorted(ids, gid)
                matched = (pos < len(ids)) & (ids[np.minimum(pos, len(ids)-1)] == gid)
                ni = f["Ndot_int"][sl].astype(float)
                fe = np.clip(f["f_esc"][sl], 0, 1)
                no = f["Ndot_outside"][sl].astype(float)
                mstar = f["M_stars"][sl] * 1e10 / f.attrs["HubbleParam"]
                ne = 0.18 * ni * fe
                total = ne + 0.18 * np.maximum(no, 0)
                inside += float(ne[matched].sum())
                corrected += float(total[matched].sum())
                threshold += float(total[mstar >= 10**9.5].sum())
                found += int(matched.sum())
            assert found == ids.size
            coverage[snap] = dict(z=rows[snap]["z"], n_massive=int(ids.size),
                internal_escaped_share=inside/float(stats["total_esc"][i]),
                corrected_host_escaped_share=corrected/float(stats["total_esc"][i]),
                rt_hosts_above_mass_threshold_share=threshold/float(stats["total_esc"][i]))
        print(snap, coverage[snap], flush=True)
    result = dict(global_source=str(source.relative_to(ROOT)),
                  mass_bins=stats["mhalo_bin_labels"].tolist(),
                  stellar_bins=stats["mstar_bin_labels"].tolist(),
                  global_rows=rows, fixed_early_mass_mix_late_fesc=float(fixed_mix),
                  fixed_mix_including_unbinned=float(fixed_mix_all),
                  massive_coverage=coverage)
    dest = ROOT / "text/manuscript_revision_statistics_20260924.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(dest, "fixed mix", fixed_mix)


if __name__ == "__main__":
    main()
