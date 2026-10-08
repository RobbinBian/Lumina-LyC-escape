#!/usr/bin/env python3
"""Quantify the separately discovered DTM scalar inconsistency; never repair it."""

import json
from pathlib import Path

import h5py
import numpy as np

from audit_stellar_escape_normalization import CATALOG_DIR, OUT_DIR, ROOT


def main():
    audit = json.loads((OUT_DIR / 'ion_102_dtm.json').read_text())
    failures = sorted(audit['failures'], key=lambda r: r['gid'])
    gids = np.array([r['gid'] for r in failures])
    edges = np.arange(7.5, 13.51, .25)
    hist = np.zeros((2, len(edges)-1))
    records = []
    with h5py.File(CATALOG_DIR / 'ion_102_dtm.hdf5', 'r') as dt, h5py.File(CATALOG_DIR / 'ion_102_dustfree.hdf5', 'r') as df:
        all_gid = dt['gid'][:]
        index = np.searchsorted(all_gid, gids)
        if not np.array_equal(all_gid[index], gids):
            raise ValueError('Failed gid match')
        mass_unit = 1e10 / float(dt.attrs['HubbleParam'])
        mass = dt['M_200'][index] * mass_unit
        massive = dt['massive_gid'][:]
        for j, fail in enumerate(failures):
            row = dict(fail)
            row['log_mhalo'] = float(np.log10(mass[j]))
            row['halo_fesc'] = float(dt['f_esc'][index[j]])
            row['stellar_fesc'] = fail['recovered_escape_sum']/fail['intrinsic_sum']
            mi = np.flatnonzero(massive == gids[j])
            row['has_massive_output'] = bool(mi.size)
            if mi.size:
                k = int(mi[0])
                rates = dt['bin_Ndot'][k]
                escape = dt['bin_f_esc'][k]
                row['map_mean_fesc'] = float(np.mean(dt['map'][k], dtype=np.float64))
                row['spectral_intrinsic'] = float(np.sum(rates))
                row['spectral_fesc'] = float(np.sum(rates*escape)/np.sum(rates))
            records.append(row)
        for start in range(0, len(all_gid), 500_000):
            stop = min(start+500_000, len(all_gid))
            if not np.array_equal(dt['gid'][start:stop], df['gid'][start:stop]):
                raise ValueError('Variants require a nontrivial gid join')
            logm = np.log10(dt['M_200'][start:stop]*mass_unit)
            rates, valid = [], []
            for f in (dt, df):
                ni = f['Ndot_int'][start:stop]
                fe = f['f_esc'][start:stop]
                no = np.nan_to_num(f['Ndot_outside'][start:stop], nan=0.)
                rates.append(.18*(ni*np.clip(fe, 0., 1.)+no))
                valid.append(np.isfinite(ni+no) & (ni+no > 0) & np.isfinite(fe))
            both = valid[0] & valid[1] & np.isfinite(logm)
            for k in (0, 1):
                hist[k] += np.histogram(logm[both], bins=edges, weights=rates[k][both])[0]
    delta_i = np.array([r['intrinsic_sum']-r['halo_intrinsic'] for r in failures])
    delta_e = .18*np.array([r['recovered_escape_sum']-r['halo_expected_escape'] for r in failures])
    delta_hist = np.histogram(np.log10(mass), bins=edges, weights=delta_e)[0]
    cache = ROOT / 'figures/_intermediate_cache/modern_astrophysics_series/fig14_dust_comparison_summary_v3_mhalo_all15.npz'
    with np.load(cache) as old:
        cached = np.vstack([old['snap102_esc_dtm'], old['snap102_esc_dustfree']])
    match = np.allclose(cached, hist, rtol=1e-9, atol=1e35)
    visible = hist[1] > 1e-4*hist[1].sum()
    change = np.divide(delta_hist, hist[1], out=np.zeros_like(delta_hist), where=hist[1]>0)
    result = dict(records=records, dust_figure_cache_matches_current_catalog=bool(match),
                  missing_intrinsic_rate=float(delta_i.sum()),
                  missing_intrinsic_percent=100*float(delta_i.sum())/audit['metrics']['total_intrinsic_stars'],
                  restored_inside_escape_delta_percent=100*float(delta_e.sum())/(.18*audit['metrics']['total_recovered_escaped_stars']),
                  dust_figure_global_ratio_delta_pp=100*float(delta_e.sum()/hist[1].sum()),
                  dust_figure_max_visible_bin_ratio_delta_pp=100*float(np.max(np.abs(change[visible]))),
                  dust_figure_logm_edges=edges.tolist(),
                  dust_figure_bin_ratio_delta_pp=(100*change).tolist(),
                  omitted_massive_maps=sum(r['has_massive_output'] and r['halo_intrinsic']==0 for r in records),
                  caution='Counterfactual replacement from the internally consistent stellar data, not an applied repair. Absorption-channel partitions require independent original output.')
    (OUT_DIR / 'snapshot102_scalar_impact.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('records','dust_figure_logm_edges','dust_figure_bin_ratio_delta_pp')},indent=2))
    print('Independent map/spectrum checks:',json.dumps([r for r in records if r['has_massive_output']],indent=2))


if __name__ == '__main__':
    main()
