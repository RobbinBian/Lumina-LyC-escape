#!/usr/bin/env python3
"""Independently verify cached selection completeness using chunked FoF masses.

Writes audit products only. Published figure caches are never modified.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures/halo_selection_verification_20260909'
CACHE = ROOT / 'figures/_intermediate_cache/multi_z/fig5_runlist_selection_completeness_thesan_definition_v2_newgc_runlists.npz'
DENOM = ROOT / 'figures/_intermediate_cache/modern_astrophysics_series/catalog_completeness_fused_v1.npz'
CHUNK = 2_000_000


def provenance(path):
    path = path.resolve()
    stat = path.stat()
    return {'path': str(path), 'size_bytes': stat.st_size,
            'mtime_utc': datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}


def cumulative(selected, all_halos):
    num = np.cumsum(selected[::-1], dtype=np.float64)[::-1]
    den = np.cumsum(all_halos[::-1], dtype=np.float64)[::-1]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0.)


def crossing(edges, comp, centers=False):
    x = (edges[:-1] + edges[1:]) * .5 if centers else edges[:-1]
    valid = np.isfinite(comp) & (x >= 8.) & (x <= 12.)
    y = np.maximum.accumulate(np.clip(comp[valid], 0., 1.))
    return float(np.interp(.9, y, x[valid])) if y[0] <= .9 <= y[-1] else None


def load_npz(path):
    with np.load(path, allow_pickle=False) as handle:
        return {name: handle[name] for name in handle.files}


def scan(snap, edges, old, old_den, compute_fine=True):
    started = time.monotonic()
    runpath = ROOT / 'tables_newgc' / f'runlist_snap{snap:03d}.npy'
    gids = np.load(runpath, mmap_mode='r')
    assert gids.ndim == 1
    assert np.all(gids[1:] > gids[:-1]), 'Runlist must be sorted and unique.'
    masterpath = ROOT / 'simtree/above' / f'fof_subhalo_tab_{snap:03d}.hdf5'
    fine_edges = np.arange(6.5, 13.801, .001) if compute_fine else np.array([6.5])
    all_hist = np.zeros(len(edges)-1, dtype=np.int64)
    selected_hist = all_hist.copy()
    all_fine = np.zeros(len(fine_edges)-1, dtype=np.int64)
    selected_fine = all_fine.copy()
    counts = {'all': 0, 'selected': 0, 'all_nonpositive': 0, 'selected_nonpositive': 0,
              'all_nonfinite': 0, 'selected_nonfinite': 0, 'all_above_hist': 0, 'selected_above_hist': 0}
    handles = []
    try:
        master = h5py.File(masterpath, 'r')
        handles.append(master)
        ds = master['Group/Group_M_Crit200']
        sourcepath = masterpath
        if ds.is_virtual:
            sources = ds.virtual_sources()
            if len(sources) == 1:
                sourcepath = (masterpath.parent / sources[0].file_name).resolve()
                source = h5py.File(sourcepath, 'r')
                handles.append(source)
                ds = source[sources[0].dset_name]
        unit = 1.e10 / float(master['Parameters'].attrs.get('HubbleParam', .6766))
        z = float(master['Header'].attrs['Redshift'])
        assert gids[0] >= 0 and gids[-1] < len(ds)
        for start in range(0, len(ds), CHUNK):
            stop = min(start + CHUNK, len(ds))
            mass = np.asarray(ds[start:stop], dtype=np.float64) * unit
            lo, hi = np.searchsorted(gids, [start, stop])
            local = np.asarray(gids[lo:hi], dtype=np.int64) - start
            for name, values, hist, fine in [('all', mass, all_hist, all_fine),
                                            ('selected', mass[local], selected_hist, selected_fine)]:
                finite = np.isfinite(values)
                counts[name] += len(values)
                counts[name + '_nonpositive'] += int(np.count_nonzero(finite & (values <= 0.)))
                counts[name + '_nonfinite'] += int(np.count_nonzero(~finite))
                logmass = np.log10(values[finite & (values > 0.)])
                counts[name + '_above_hist'] += int(np.count_nonzero(logmass > edges[-1]))
                hist += np.histogram(logmass, edges)[0]
                if compute_fine:
                    fine += np.histogram(logmass, fine_edges)[0]
    finally:
        for handle in reversed(handles):
            handle.close()
    comp = cumulative(selected_hist, all_hist)
    fine_comp = cumulative(selected_fine, all_fine) if compute_fine else np.array([])
    prefix = f'snap{snap:03d}'
    checks = {}
    for label, reference in [('selection_cache', old), ('denominator_cache', old_den)]:
        for quantity, fresh in [('all_hist', all_hist), ('selected_hist', selected_hist)]:
            key = f'{prefix}_{quantity}'
            if key in reference:
                delta = fresh - reference[key]
                checks[label + '_' + quantity] = {'identical': bool(np.array_equal(fresh, reference[key])),
                                                  'different_bins': int(np.count_nonzero(delta)),
                                                  'max_absolute_bin_difference': int(np.max(np.abs(delta))),
                                                  'sum_difference': int(np.sum(delta))}
    report = {'snapshot': snap, 'redshift': z, 'counts': counts, 'runlist_source': provenance(runpath),
              'fof_master': provenance(masterpath), 'fof_mass_field': provenance(sourcepath),
              'cache_comparisons': checks,
              'log10_m90_using_lower_edges': crossing(edges, comp),
              'log10_m90_using_centers': crossing(edges, comp, True),
              'log10_m90_fine_0p001_dex_bins': crossing(fine_edges, fine_comp) if compute_fine else None,
              'elapsed_seconds': time.monotonic() - started}
    (OUT / f'completeness_snap{snap:03d}.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(OUT / f'completeness_snap{snap:03d}.npz', mass_edges=edges,
                        all_hist=all_hist, selected_hist=selected_hist, cum_comp=comp,
                        fine_mass_edges=fine_edges, all_fine_hist=all_fine,
                        selected_fine_hist=selected_fine, fine_cum_comp=fine_comp)
    print(json.dumps(report), flush=True)
    return report, comp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old, old_den = load_npz(CACHE), load_npz(DENOM)
    edges = old['mass_edges']
    curves = np.asarray([old[f'snap{snap:03d}_cum_comp'] for snap in old['snaps']])
    median = np.nanmedian(curves, axis=0)
    report = {'selection_cache': provenance(CACHE), 'denominator_cache': provenance(DENOM),
              'cached_snapshots': old['snaps'].tolist(), 'definition': str(old['definition']),
              'mass_bin_width_dex': float(edges[1] - edges[0]),
              'cached_median_log10_m90_using_centers': crossing(edges, median, True),
              'cached_median_log10_m90_using_lower_edges': crossing(edges, median),
              'snapshots': []}
    (OUT / 'completeness_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    for snap in (121, 106, 66):
        row, comp = scan(snap, edges, old, old_den)
        report['snapshots'].append(row)
        if snap == 66:
            median15 = np.nanmedian(np.vstack([curves, comp]), axis=0)
            report['median_15_log10_m90_using_lower_edges'] = crossing(edges, median15)
            report['median_15_log10_m90_using_centers'] = crossing(edges, median15, True)
        (OUT / 'completeness_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
