#!/usr/bin/env python3
"""Read-only, full-population audit of mixed stellar escaped-rate units."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
OUT_DIR = ROOT / 'figures/stellar_escape_normalization_audit'
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
AGE_EDGES = np.r_[np.linspace(0, 50, 201), 75., 100., 150., 300., 1000., 5000., np.inf]
AGE_LIMITS = np.array([3., 5., 10., 30.])
MODES = ('empty', 'zero', 'rate', 'share', 'unclassified', 'invalid')


def block_reduce(values, offsets, maximum=False):
    counts = np.diff(offsets)
    nonempty = counts > 0
    out = np.zeros(counts.size, dtype=np.float64)
    if np.any(nonempty):
        op = np.maximum if maximum else np.add
        out[nonempty] = op.reduceat(values, offsets[:-1][nonempty])
    return out


def classify_blocks(intrinsic, escaped, offsets):
    """Classify storage units without using the halo values being tested."""
    counts = np.diff(offsets)
    bad = ~np.isfinite(intrinsic) | ~np.isfinite(escaped) | (intrinsic < 0) | (escaped < 0)
    ni = np.where(np.isfinite(intrinsic), intrinsic, 0.)
    ne = np.where(np.isfinite(escaped), escaped, 0.)
    si = block_reduce(ni, offsets)
    se = block_reduce(ne, offsets)
    invalid = block_reduce(bad.astype(float), offsets) > 0
    mode = np.full(counts.size, 4, dtype=np.int8)
    mode[counts == 0] = 0
    mode[(counts > 0) & (se == 0)] = 1
    positive = (counts > 0) & (si > 0) & (se > 0)
    ratio = np.divide(se, si, out=np.zeros_like(se), where=si > 0)
    # Sampling noise can put a dimensionless share slightly above one.
    # Storage units differ by ~50 dex; closure against the halo is tested later.
    share = positive & (si > 1e20) & (ratio < 1e-20)
    rate = positive & ~share & (ratio >= 1e-20)
    mode[share] = 3
    mode[rate] = 2
    mode[invalid] = 5
    scale = np.where(share, si, 1.)
    return mode, scale, si, se, int(bad.sum())


def audit_file(path, out_dir=None, chunk_stars=2_000_000, chunk_halos=100_000):
    path = Path(path)
    before = path.stat()
    begin = time.monotonic()
    counts_mode = np.zeros(len(MODES), dtype=np.int64)
    source_counts_mode = np.zeros(len(MODES), dtype=np.int64)
    intrinsic_mode = np.zeros(len(MODES))
    escaped_mode = np.zeros(len(MODES))
    hist = np.zeros((3, AGE_EDGES.size - 1))
    young = np.zeros((3, AGE_LIMITS.size))
    age_weighted_sum = np.zeros(3)
    age_weight_total = np.zeros(3)
    examples = {name: [] for name in MODES}
    failures = []
    metrics = dict(blocks_scanned=0, stars_scanned=0, invalid_star_values=0,
                   invalid_ages=0, unmatched_gids=0, duplicate_main_rows=0,
                   intrinsic_closure_failures=0, escaped_closure_failures=0,
                   total_intrinsic_stars=0., total_raw_escaped_stars=0.,
                   total_recovered_escaped_stars=0., total_matched_halo_intrinsic=0.,
                   total_matched_halo_escaped=0., max_intrinsic_relative_error=0.,
                   max_escaped_fraction_error=0.)
    with h5py.File(path, 'r', rdcc_nbytes=32 * 1024 * 1024) as f:
        st = f['stars']
        offsets = st['offset'][:].astype(np.int64)
        nblock = len(st['gid'])
        nstar = len(st['Ndot_int'])
        if len(offsets) != nblock + 1 or offsets[0] != 0 or offsets[-1] != nstar:
            raise ValueError(f'{path}: invalid offset endpoints')
        if np.any(offsets[1:] < offsets[:-1]):
            raise ValueError(f'{path}: nonmonotonic offsets')
        for key in ('Ndot_esc', 'age_star', 'particle_ids'):
            if len(st[key]) != nstar:
                raise ValueError(f'{path}: {key} length differs from Ndot_int')
        gid = f['gid'][:]
        parent_i = f['Ndot_int'][:]
        parent_f = f['f_esc'][:]
        if np.any(gid[1:] <= gid[:-1]):
            raise ValueError(f'{path}: main gid must be sorted and unique')
        seen = np.zeros(gid.size, dtype=bool)
        metadata = dict(path=str(path.resolve()), size_bytes=before.st_size,
                        mtime_ns=before.st_mtime_ns, redshift=float(f.attrs['Redshift']),
                        n_main=int(gid.size), n_blocks=nblock, n_stars=nstar,
                        age_units=str(st['age_star'].attrs.get('units', 'Gyr by pipeline convention')))
        b0 = 0
        while b0 < nblock:
            by_stars = np.searchsorted(offsets, offsets[b0] + chunk_stars, side='right') - 1
            b1 = min(nblock, b0 + chunk_halos, max(b0 + 1, int(by_stars)))
            a, b = int(offsets[b0]), int(offsets[b1])
            local = offsets[b0:b1 + 1] - a
            ni = np.asarray(st['Ndot_int'][a:b], dtype=float)
            ne = np.asarray(st['Ndot_esc'][a:b], dtype=float)
            age = np.asarray(st['age_star'][a:b], dtype=float) * 1000.
            mode, scale, si, se, nbad = classify_blocks(ni, ne, local)
            recovered = se * scale
            block_counts = np.diff(local)
            counts_mode += np.bincount(mode, minlength=len(MODES))
            source_counts_mode += np.bincount(mode, weights=block_counts, minlength=len(MODES)).astype(np.int64)
            intrinsic_mode += np.bincount(mode, weights=si, minlength=len(MODES))
            escaped_mode += np.bincount(mode, weights=recovered, minlength=len(MODES))
            sg = st['gid'][b0:b1]
            index = np.searchsorted(gid, sg)
            exists = index < gid.size
            exists[exists] &= gid[index[exists]] == sg[exists]
            idx = index[exists]
            metrics['unmatched_gids'] += int((~exists).sum())
            metrics['duplicate_main_rows'] += int(seen[idx].sum() + idx.size - np.unique(idx).size)
            seen[idx] = True
            expected_i = np.zeros(b1 - b0)
            expected_f = np.zeros(b1 - b0)
            expected_i[exists] = parent_i[idx]
            expected_f[exists] = parent_f[idx]
            expected_e = expected_i * expected_f
            close_i = np.isclose(si, expected_i, rtol=1e-7, atol=0.)
            recovered_f = np.divide(recovered, expected_i, out=np.zeros_like(si), where=expected_i > 0)
            close_e = np.isclose(recovered, expected_e, rtol=1e-7, atol=0.)
            bad_i = exists & ~close_i
            bad_e = exists & ~close_e
            metrics['intrinsic_closure_failures'] += int(bad_i.sum())
            metrics['escaped_closure_failures'] += int(bad_e.sum())
            rel_i = np.divide(np.abs(si - expected_i), expected_i, out=np.zeros_like(si), where=expected_i > 0)
            metrics['max_intrinsic_relative_error'] = max(metrics['max_intrinsic_relative_error'], float(np.max(rel_i, initial=0.)))
            metrics['max_escaped_fraction_error'] = max(metrics['max_escaped_fraction_error'], float(np.max(np.abs(recovered_f[exists] - expected_f[exists]), initial=0.)))
            for k, name in enumerate(MODES):
                for j in np.flatnonzero(mode == k)[:max(0, 3 - len(examples[name]))]:
                    examples[name].append(dict(gid=int(sg[j]), n_stars=int(block_counts[j]),
                                               intrinsic_sum=float(si[j]), raw_escape_sum=float(se[j]),
                                               restored_escape_fraction=float(recovered_f[j]),
                                               halo_escape_fraction=float(expected_f[j])))
            for j in np.flatnonzero(bad_i | bad_e | ~exists | (mode >= 4))[:max(0, 100 - len(failures))]:
                failures.append(dict(gid=int(sg[j]), block=int(b0 + j), mode=MODES[int(mode[j])],
                                     intrinsic_sum=float(si[j]), halo_intrinsic=float(expected_i[j]),
                                     raw_escape_sum=float(se[j]), recovered_escape_sum=float(recovered[j]),
                                     halo_expected_escape=float(expected_e[j])))
            metrics['blocks_scanned'] += b1 - b0
            metrics['stars_scanned'] += b - a
            metrics['invalid_star_values'] += nbad
            metrics['invalid_ages'] += int((~np.isfinite(age) | (age < 0)).sum())
            metrics['total_intrinsic_stars'] += float(si.sum())
            metrics['total_raw_escaped_stars'] += float(se.sum())
            metrics['total_recovered_escaped_stars'] += float(recovered.sum())
            metrics['total_matched_halo_intrinsic'] += float(expected_i.sum())
            metrics['total_matched_halo_escaped'] += float(expected_e.sum())
            good_age = np.isfinite(age) & (age >= 0)
            age_bin = np.searchsorted(AGE_EDGES, age[good_age], side='right') - 1
            star_scale = np.repeat(scale, block_counts)
            for row, weights in enumerate((ni, ne, ne * star_scale)):
                valid = np.isfinite(weights[good_age]) & (weights[good_age] >= 0)
                wa = weights[good_age][valid]
                ta = age[good_age][valid]
                hist[row] += np.bincount(age_bin[valid], weights=wa, minlength=hist.shape[1])
                age_weight_total[row] += float(wa.sum())
                age_weighted_sum[row] += float(np.sum(wa * ta))
                for j, limit in enumerate(AGE_LIMITS):
                    young[row, j] += float(wa[ta <= limit].sum())
            b0 = b1
            if b0 == nblock or metrics['blocks_scanned'] % 2_000_000 < chunk_halos:
                print(f'{path.name}: {b0:,}/{nblock:,} halos; {b:,}/{nstar:,} stars; share={counts_mode[3]:,}; closure failures={metrics["escaped_closure_failures"]:,}', flush=True)
        metrics['missing_main_rows'] = int((~seen).sum())
        metrics['missing_main_intrinsic'] = float(parent_i[~seen].sum())
    after = path.stat()
    unchanged = before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
    denom = age_weight_total[:, None]
    young_fraction = np.divide(young, denom, out=np.full_like(young, np.nan), where=denom > 0)
    mean_age = np.divide(age_weighted_sum, age_weight_total, out=np.full(3, np.nan), where=age_weight_total > 0)
    median_age = []
    for row in hist:
        k = int(np.searchsorted(np.cumsum(row), .5 * row.sum()))
        median_age.append([float(AGE_EDGES[k]), float(AGE_EDGES[k + 1])])
    result = dict(audit_version=2, metadata=metadata, metrics=metrics, input_unchanged=unchanged,
                  elapsed_seconds=time.monotonic() - begin,
                  mode_counts=dict(zip(MODES, map(int, counts_mode))),
                  mode_star_counts=dict(zip(MODES, map(int, source_counts_mode))),
                  intrinsic_by_mode=dict(zip(MODES, map(float, intrinsic_mode))),
                  recovered_escaped_by_mode=dict(zip(MODES, map(float, escaped_mode))),
                  age_limits_myr=AGE_LIMITS.tolist(),
                  age_rows=['intrinsic', 'raw_escaped', 'recovered_escaped'],
                  young_fractions=young_fraction.tolist(), mean_age_myr=mean_age.tolist(),
                  median_age_brackets_myr=median_age, age_weight_total=age_weight_total.tolist(),
                  examples=examples, failures=failures)
    result['validation_passed'] = unchanged and not any(metrics[k] for k in (
        'invalid_star_values', 'invalid_ages', 'unmatched_gids', 'duplicate_main_rows',
        'intrinsic_closure_failures', 'escaped_closure_failures', 'missing_main_rows')) and not counts_mode[4:].sum()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / (path.stem + '.json')
        target.write_text(json.dumps(result, indent=2) + '\n')
        np.savez_compressed(out_dir / (path.stem + '.npz'), age_edges_myr=AGE_EDGES,
                            hist_intrinsic=hist[0], hist_raw_escaped=hist[1],
                            hist_recovered_escaped=hist[2], young_rates=young,
                            age_limits_myr=AGE_LIMITS)
        print(f'Wrote {target}; validation_passed={result["validation_passed"]}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path)
    parser.add_argument('--task', type=int, choices=range(30))
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--chunk-stars', type=int, default=2_000_000)
    args = parser.parse_args()
    path = args.path
    if path is None:
        if args.task is None:
            parser.error('supply --path or --task')
        snap = SNAPS[args.task // 2]
        variant = ('dustfree', 'dtm')[args.task % 2]
        path = CATALOG_DIR / f'ion_{snap:03d}_{variant}.hdf5'
    audit_file(path, args.out_dir, chunk_stars=args.chunk_stars)


if __name__ == '__main__':
    main()
