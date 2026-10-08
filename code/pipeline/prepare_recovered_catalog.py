"""Prepare corrected recovery-only catalogues without modifying production."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

from config import get_groupcat_path, get_simpath
from correct_outside_stars import (COSMO, H100, F_CLOUD, precompute_bpass_ndot,
                                   make_interpolators)
from merge_recovered_catalog import _classification
from prepare_rt_recovery import identity


def roundoff_safe_points(points, grid, tolerance=1e-6):
    """Keep nominal grid endpoints inside despite log10 roundoff across CPUs."""
    points = np.array(points, dtype=np.float64, copy=True)
    for axis, values in enumerate(grid):
        lo, hi = float(values[0]), float(values[-1])
        below = (points[:, axis] < lo) & (points[:, axis] >= lo - tolerance)
        above = (points[:, axis] > hi) & (points[:, axis] <= hi + tolerance)
        points[below, axis] = lo
        points[above, axis] = hi
    return points


def read_rows(ds, ids, span=4096):
    """Read bounded contiguous intervals instead of a large HDF5 fancy index."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(ds)):
        raise ValueError('Invalid row indices')
    order = np.argsort(ids, kind='stable')
    sorted_ids = ids[order]
    out = np.empty((len(ids),) + ds.shape[1:], dtype=ds.dtype)
    start = 0
    while start < len(ids):
        first = int(sorted_ids[start])
        end = int(np.searchsorted(sorted_ids, first + span))
        last = int(sorted_ids[end - 1]) + 1
        out[order[start:end]] = ds[first:last][sorted_ids[start:end] - first]
        start = end
    return out


def packed_particle_fields(pt4, offsets, lengths, fields, max_span=1000000):
    """Pack selected FoF particle ranges, coalescing nearby reads."""
    offsets, lengths = np.asarray(offsets, dtype=np.int64), np.asarray(lengths, dtype=np.int64)
    if np.any(lengths < 0) or np.any(offsets < 0):
        raise ValueError('Negative particle ranges')
    cumulative = np.concatenate(([0], np.cumsum(lengths)))
    out = {name: np.empty((int(cumulative[-1]),) + pt4[name].shape[1:], dtype=pt4[name].dtype)
           for name in fields}
    active = np.flatnonzero(lengths > 0)
    active = active[np.argsort(offsets[active], kind='stable')]
    if len(active) > 1 and np.any(offsets[active[1:]] < (offsets + lengths)[active[:-1]]):
        raise ValueError('FoF particle ranges overlap')
    pos = 0
    while pos < len(active):
        first = int(offsets[active[pos]])
        last = int(first + lengths[active[pos]])
        stop = pos + 1
        while stop < len(active):
            i = active[stop]
            end = int(offsets[i] + lengths[i])
            if offsets[i] > last + 128 or end - first > max_span:
                break
            last = end
            stop += 1
        for name in fields:
            if last > len(pt4[name]):
                raise ValueError(f'Particle range beyond {name}')
            values = pt4[name][first:last]
            for i in active[pos:stop]:
                lo = int(offsets[i] - first)
                out[name][cumulative[i]:cumulative[i+1]] = values[lo:lo+lengths[i]]
        pos = stop
    return out, cumulative


def selected_properties(snap, gids, massive_gids, interpolators, n_bins):
    """Current FoF properties and the production outside-star correction."""
    gids = np.asarray(gids, dtype=np.int64)
    interp_total, interp_bins = interpolators
    with h5py.File(get_groupcat_path(snap), 'r') as gc, h5py.File(
            Path(get_simpath(snap)) / f'snap_{snap:03d}.hdf5', 'r') as sf:
        group = gc['Group']
        mass = read_rows(group['GroupMassType'], gids)
        props = dict(M_200=read_rows(group['Group_M_Crit200'], gids),
                     R_200=read_rows(group['Group_R_Crit200'], gids),
                     M_gas=mass[:, 0], M_stars=mass[:, 4],
                     SFR_200=read_rows(group['GroupSFR'], gids),
                     subhalo_id=read_rows(group['GroupFirstSub'], gids) if 'GroupFirstSub' in group
                     else np.full(len(gids), -1, dtype=np.int64))
        centers = read_rows(group['GroupPos'], gids).astype(np.float64)
        lengths = read_rows(group['GroupLenType'], gids)[:, 4]
        offsets = read_rows(group['GroupOffsetType'], gids)[:, 4]
        fields = ('IntCoordinates', 'GFM_StellarFormationTime', 'GFM_Metallicity',
                  'GFM_InitialMass', 'Masses', 'ParticleIDs')
        stars, packed_offsets = packed_particle_fields(sf['PartType4'], offsets, lengths, fields)
        box = float(sf['Header'].attrs['BoxSize'])
        redshift = 1. / float(sf['Header'].attrs['Time']) - 1.
        print(f'Snapshot {snap}: read {len(gids)} FoF groups and {len(stars["Masses"])} particles', flush=True)
    owner = np.repeat(np.arange(len(gids)), lengths)
    coords = stars['IntCoordinates'].astype(np.float64) * (box / 2**32)
    dx = coords - centers[owner]
    dx -= box * np.floor((dx + 0.5 * box) / box)
    distance = np.linalg.norm(dx, axis=1)
    real = stars['GFM_StellarFormationTime'] > 0
    inside = real & (distance <= props['R_200'][owner])
    props['M_stars_groupcat_original'] = props['M_stars'].copy()
    props['M_stars_r200_recomputed'] = np.bincount(owner[inside],
        weights=stars['Masses'][inside], minlength=len(gids))
    outside = real & (distance > props['R_200'][owner])
    a_form = stars['GFM_StellarFormationTime'][outside]
    age = np.clip(COSMO.age(redshift).value - COSMO.age(1. / np.clip(a_form, 1e-4, 1.) - 1.).value, 1e-3, 100.)
    metallicity = np.clip(stars['GFM_Metallicity'][outside], 1e-5, 0.04)
    mass_msun = stars['GFM_InitialMass'][outside] * 1e10 / H100
    points = np.column_stack((np.log10(metallicity), np.log10(age)))
    points = roundoff_safe_points(points, interp_total.grid)
    rates = interp_total(points) * mass_msun
    ndot_out = np.bincount(owner[outside], weights=rates, minlength=len(gids))
    # Keep this array on the full halo axis; the production correction uses it
    # to locate massive entries by main-catalogue index.
    bins = np.zeros((len(gids), n_bins))
    is_massive = np.isin(gids[owner[outside]], massive_gids)
    for ib, interp in enumerate(interp_bins):
        bins[:, ib] = np.bincount(owner[outside][is_massive],
            weights=interp(points[is_massive]) * mass_msun[is_massive], minlength=len(gids))
    if not np.isfinite(ndot_out).all() or not np.isfinite(bins).all():
        raise ValueError('Nonfinite outside-source correction')
    return props, ndot_out, bins, stars, packed_offsets


def corrected_fields(raw, ndot_out, outside_bins, edges):
    ndot = raw['Ndot_int']
    total = ndot + ndot_out
    escaped = raw['f_esc'] * ndot + F_CLOUD * ndot_out
    out = dict(Ndot_outside=ndot_out, Ndot_int_corr=total, Ndot_esc_corr=escaped,
               f_esc_corr=escaped / total)
    for name in ('f_abs', 'f_HI', 'f_HeI', 'f_HeII'):
        out[name + '_corr'] = raw[name] * ndot / total
    if 'massive_gid' in raw:
        mp = np.searchsorted(raw['gid'], raw['massive_gid'])
        b_out = outside_bins[mp]
        b_total = raw['bin_Ndot'] + b_out
        b_esc = raw['bin_Ndot'] * raw['bin_f_esc'] + F_CLOUD * b_out
        out['bin_Ndot_outside'] = b_out
        out['bin_f_esc_corr'] = np.divide(b_esc, b_total, out=np.zeros_like(b_total), where=b_total > 0)
        masks = ((edges[:-1] >= 13.6) & (edges[1:] <= 24.59),
                 (edges[:-1] >= 24.59) & (edges[1:] <= 54.42), edges[:-1] >= 54.42)
        for name, mask in zip(('HI', 'HeI', 'HeII'), masks):
            n, d = b_esc[:, mask].sum(axis=1), b_total[:, mask].sum(axis=1)
            out[f'f_esc_{name}_corr'] = np.divide(n, d, out=np.zeros_like(d), where=d > 0)
    return out


def load_partials(records):
    chunks, star_chunks, offsets = {}, {}, [0]
    for record in records:
        path = record['path']
        if identity(path) != record:
            raise ValueError(f'Partial changed since RT verification: {path}')
        with h5py.File(path, 'r') as f:
            for key, obj in f.items():
                if isinstance(obj, h5py.Dataset) and key != 'bin_edges_eV':
                    chunks.setdefault(key, []).append(obj[:])
            for key, obj in f['stars'].items():
                if key != 'offset':
                    star_chunks.setdefault(key, []).append(obj[:])
            offsets.extend((f['stars/offset'][1:] + offsets[-1]).tolist())
    raw = {k: np.concatenate(v) for k, v in chunks.items()}
    star = {k: np.concatenate(v) for k, v in star_chunks.items()}
    star['offset'] = np.asarray(offsets, dtype=np.int64)
    main_order = np.argsort(raw['gid'])
    massive_order = np.argsort(raw.get('massive_gid', np.array([], dtype=np.int64)))
    massive_fields = {'massive_gid', 'bin_L', 'bin_Ndot', 'bin_f_esc', 'bin_f_abs',
                      'bin_f_src', 'bin_l_abs', 'radial_avg', 'mu', 'mu2', 'map'}
    for k in raw:
        raw[k] = raw[k][massive_order if k in massive_fields else main_order]
    if len(np.unique(raw['gid'])) != len(raw['gid']):
        raise ValueError('Duplicate recovered halo')
    return raw, star


def verify_star_membership(gids, particle_ids, offsets, star):
    positions = {int(g): i for i, g in enumerate(gids)}
    for j, gid in enumerate(star['gid']):
        i = positions[int(gid)]
        ids = particle_ids[offsets[i]:offsets[i+1]]
        recovered = star['particle_ids'][star['offset'][j]:star['offset'][j+1]]
        if len(np.unique(recovered)) != len(recovered) or not np.isin(recovered, ids).all():
            raise ValueError(f'Recovered star membership mismatch: {gid}')


def write_recovered(base_path, output, raw, star, props, ndot_out, bins, edges):
    values = dict(raw, **props)
    values.update(corrected_fields(raw, ndot_out, bins, edges))
    with h5py.File(base_path, 'r') as base, h5py.File(output, 'x') as out:
        classes = _classification(base)
        for k, v in base.attrs.items():
            out.attrs[k] = v
        for name, kind in classes.items():
            if kind in ('main', 'massive'):
                shape = (len(raw['gid']) if kind == 'main' else len(raw.get('massive_gid', [])),) + base[name].shape[1:]
                if name in values:
                    data = np.asarray(values[name], dtype=base[name].dtype)
                elif kind == 'massive' and shape[0] == 0:
                    data = np.empty(shape, dtype=base[name].dtype)
                else:
                    raise ValueError(f'Uncomputed production field: {name}')
                if data.shape != shape or (data.dtype.kind in 'fc' and not np.isfinite(data).all()):
                    raise ValueError(f'Invalid recovery field: {name}')
                ds = out.create_dataset(name, data=data, dtype=base[name].dtype)
                for k, v in base[name].attrs.items():
                    ds.attrs[k] = v
            elif kind == 'stars':
                group = out.create_group('stars')
                for k, v in base['stars'].attrs.items():
                    group.attrs[k] = v
                for name, source in base['stars'].items():
                    if name == 'gid_pre_relabel':
                        data = star['gid']
                    elif name == 'gid_unresolved_mask':
                        data = np.zeros(len(star['gid']), dtype=np.uint8)
                    else:
                        data = star[name]
                    ds = group.create_dataset(name, data=np.asarray(data, dtype=source.dtype), dtype=source.dtype)
                    for k, v in source.attrs.items():
                        ds.attrs[k] = v
            elif name != 'outside_only':
                base.copy(name, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--completion', type=Path, required=True)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--report-dir', type=Path, required=True)
    ap.add_argument('--snap', type=int, required=True)
    args = ap.parse_args()
    completion = json.loads(args.completion.read_text())
    parent = json.loads(args.parent.read_text())
    records = {r['model']: r for r in completion['outputs'] if r['snap'] == args.snap}
    if set(records) != {'dtm', 'dustfree'} or completion['status'] != 'rt_complete':
        raise ValueError('Verified two-model RT completion required')
    originals = {model: Path(f'/orcd/pool/008/yuanbian/LyC/catalogs_newgc/ion_{args.snap:03d}_{model}.hdf5')
                 for model in records}
    for model, path in originals.items():
        expected = next(e for e in parent['input_catalogues'] if Path(e['path']).name == path.name)
        if identity(path) != expected:
            raise ValueError(f'Production changed since campaign inventory: {path}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    raw, star = load_partials(records['dtm']['partials'])
    targets = np.sort(np.asarray([g for t in parent['tasks'] if t['snap'] == args.snap for g in t['gids']], dtype=np.int64))
    if not np.array_equal(raw['gid'], targets):
        raise ValueError('Recovery target mismatch')
    with h5py.File(originals['dtm'], 'r') as base:
        edges = base['bin_edges_eV'][:]
        # Distributed existing rows test both FoF indexing and correction values.
        control_pos = np.linspace(0, len(base['gid'])-1, 12, dtype=np.int64)
        control_ids = read_rows(base['gid'], control_pos)
        control_fields = {k: read_rows(base[k], control_pos) for k in
                          ('M_200', 'R_200', 'M_gas', 'M_stars', 'SFR_200', 'Ndot_outside')}
    interpolators = make_interpolators(*precompute_bpass_ndot(edges))
    cp, cn, _, _, _ = selected_properties(args.snap, control_ids, [], interpolators, len(edges)-1)
    controls = {}
    for name, expected in control_fields.items():
        actual = cn if name == 'Ndot_outside' else cp[name]
        if not np.allclose(actual, expected, rtol=2e-5, atol=1e-8, equal_nan=False):
            raise ValueError(f'Production cross-check failed for {name}: {actual} versus {expected}')
        controls[name] = float(np.max(np.abs(actual-expected) / np.maximum(np.abs(expected), 1e-30)))
    props, ndot_out, bins, particles, offsets = selected_properties(
        args.snap, targets, raw.get('massive_gid', []), interpolators, len(edges)-1)
    verify_star_membership(targets, particles['ParticleIDs'], offsets, star)
    outputs = []
    for model in ('dtm', 'dustfree'):
        if model != 'dtm':
            raw, star = load_partials(records[model]['partials'])
            if not np.array_equal(raw['gid'], targets):
                raise ValueError('Model target mismatch')
            verify_star_membership(targets, particles['ParticleIDs'], offsets, star)
        path = args.output_dir / originals[model].name
        write_recovered(originals[model], path, raw, star, props, ndot_out, bins, edges)
        outputs.append(identity(path))
    allowed = args.report_dir / f'allowed_{args.snap:03d}.npy'
    np.save(allowed, targets)
    report = dict(status='corrected_recovery_ready', snap=args.snap, halos_per_model=len(targets),
                  created_utc=datetime.now(timezone.utc).isoformat(), crosscheck_relative_errors=controls,
                  outputs=outputs, allowed_gids=str(allowed.resolve()), outside_photon_rate=float(ndot_out.sum()))
    (args.report_dir / f'prepared_{args.snap:03d}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
