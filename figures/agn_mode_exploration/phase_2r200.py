#!/usr/bin/env python3
"""Full-snapshot, periodic 2 R200 phase census and paired R200/2 R200 LOS.

Each gas cell contributes to every halo aperture containing its centre.
FoF membership is used only to identify halos and their stellar sources.
Production scan shards, LOS shards, and the final cache are immutable by
convention and reusable only with the same manifest fingerprint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT = ROOT / 'simtree/above/snap_121.hdf5'
FOF = ROOT / 'simtree/above/fof_subhalo_tab_121.hdf5'
DEFAULT_WORK = HERE / 'data/phase_2r200_snap121'
LAM = np.logspace(-2.2, -0.4, 19)
LOGT = np.linspace(2., 8., 121)
LOGN = np.linspace(-6., 3., 181)
SHAPE = (18, 120, 180)
HFRAC, PROTON, KB = 0.76, 1.67262192e-24, 1.380649e-16
RHO_CGS = 1.989e43 / 3.085678e21**3
KPC_CM = 3.085678e21
TEMP_FACTOR = (2. / 3.) * 1.e10 * (4. / (8. - 5. * .24)) * PROTON / KB
NDRAW, NRAY, MAX_STEPS = 32, 64, 12000
SEED = 2026
VERSION = '2r200-fullgas-v1'
T0 = time.monotonic()


def log(msg):
    print(f'[{time.monotonic()-T0:8.1f}s] {msg}', flush=True)


def save_npz(path, **data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def load_meta(work):
    with np.load(Path(work) / 'meta.npz') as d:
        return dict(d)


def completed(path, fingerprint):
    if not Path(path).exists():
        return False
    with np.load(path) as d:
        return str(d['fingerprint']) == str(fingerprint) and bool(d['complete'])


def prepare(args):
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'meta.npz').exists():
        d = load_meta(work)
        assert int(d['scan_parts']) == args.scan_parts
        assert int(d['los_parts']) == args.los_parts
        assert str(d['version']) == VERSION
        log(f'Reusing manifest {d["fingerprint"]}')
        return
    with h5py.File(FOF, 'r') as f:
        h = float(f['Parameters'].attrs['HubbleParam'])
        z = float(f['Header'].attrs['Redshift'])
        box = float(f['Header'].attrs['BoxSize'])
        mass = f['Group/Group_M_Crit200'][:].astype(float) * 1.e10 / h
        band = np.flatnonzero((mass >= 10.**10.5) & (mass < 10.**11.5))
        hi = int(band[-1]) + 1
        lent = f['Group/GroupLenType'][:hi]
        offt = f['Group/GroupOffsetType'][:hi]
        pos = f['Group/GroupPos'][:hi].astype(float)
        radius = f['Group/Group_R_Crit200'][:hi].astype(float)
    gids = band[(lent[band, 5] > 0) & (lent[band, 0] > 50)]
    with h5py.File(SNAPSHOT, 'r') as f:
        bh = f['PartType5']
        bm, md, bondi, edd = [bh[k][:].astype(float) for k in
                              ('BH_Mass', 'BH_Mdot', 'BH_MdotBondi', 'BH_MdotEddington')]
        ncells = f['PartType0/IntCoordinates'].shape[0]
    idx = np.array([int(offt[g, 5]) + np.argmax(bm[int(offt[g, 5]):int(offt[g, 5]+lent[g, 5])])
                    for g in gids])
    with np.errstate(divide='ignore', invalid='ignore'):
        lam = md[idx] / edd[idx]
        ratio = md[idx] / bondi[idx]
    lb = np.searchsorted(LAM, lam, side='right') - 1
    keep = np.isfinite(ratio) & (ratio > .95) & np.isfinite(lam) & (lb >= 0) & (lb < 18)
    gids, lam, lb = gids[keep], lam[keep], lb[keep]
    counts = np.bincount(lb, minlength=18)
    with np.load(HERE / 'data/gas_tn_r200_wide_snap121.npz') as old:
        np.testing.assert_array_equal(counts, old['n_halo'])
    rng = np.random.default_rng(SEED)
    chosen = []
    for b in range(18):
        pool = np.flatnonzero((lb == b) & (lent[gids, 4] > 0))
        chosen.extend(rng.choice(pool, min(1000, len(pool)), replace=False))
    chosen = np.sort(np.asarray(chosen, dtype=np.int64))
    slot = np.full(len(gids), -1, dtype=np.int32)
    slot[chosen] = np.arange(len(chosen), dtype=np.int32)
    d = dict(version=VERSION, z=z, h=h, box=box, n_cells=ncells,
             snapshot=str(SNAPSHOT.resolve()), fof=str(FOF.resolve()),
             gids=gids, pos=pos[gids] % box, r200=radius[gids], m200=mass[gids],
             lam=lam, lam_bin=lb, n_halo=counts, los_indices=chosen, los_slot=slot,
             star_offset=offt[gids, 4], star_count=lent[gids, 4],
             lam_edges=LAM, logT_edges=LOGT, logn_edges=LOGN,
             aperture_factor=2., los_guard_factor=3.,
             scan_parts=args.scan_parts, los_parts=args.los_parts,
             draws=NDRAW, rays=NRAY, seed=SEED)
    digest = hashlib.sha256()
    for key, value in sorted(d.items()):
        digest.update(key.encode())
        digest.update(np.asarray(value).tobytes())
    d['fingerprint'] = digest.hexdigest()
    save_npz(work / 'meta.npz', **d)
    log(f'Manifest: {len(gids):,} halos, {len(chosen):,} LOS targets, {ncells:,} gas cells; counts match old cache')


def periodic_matches(xyz, centres, radii, box, tree=None, workers=1):
    """Return all (gas-index, halo-index, displacement) aperture matches."""
    tree = tree or cKDTree(centres % box, boxsize=box)
    maximum = float(np.max(radii))
    dist, _ = tree.query(xyz % box, distance_upper_bound=maximum, workers=workers)
    candidate = np.flatnonzero(np.isfinite(dist))
    if not candidate.size:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 3))
    neighbours = tree.query_ball_point(xyz[candidate] % box, maximum,
                                      workers=workers, return_sorted=False)
    sizes = np.fromiter((len(v) for v in neighbours), dtype=int, count=len(candidate))
    cells = np.repeat(candidate, sizes)
    halos = np.concatenate(neighbours).astype(np.int64)
    delta = xyz[cells] - centres[halos]
    delta -= box * np.rint(delta / box)
    inside = np.einsum('ij,ij->i', delta, delta) <= radii[halos]**2
    return cells[inside], halos[inside], delta[inside]


def read_rows(dataset, start, stop, rows, block=65536):
    """Read sorted unique rows without expensive HDF5 point selections."""
    bins = rows // block
    occupied = np.unique(bins)
    if len(occupied) * block > .3 * (stop-start):
        return dataset[start:stop][rows]
    result = np.empty((len(rows),) + dataset.shape[1:], dtype=dataset.dtype)
    for b in occupied:
        lo, hi = np.searchsorted(bins, [b, b+1])
        first = int(b * block)
        result[lo:hi] = dataset[start+first:min(stop, start+first+block)][rows[lo:hi]-first]
    return result


def phase_indices(temp, nh):
    ti = np.searchsorted(LOGT, np.log10(np.maximum(temp, 1.e-100)), side='right')-1
    ni = np.searchsorted(LOGN, np.log10(np.maximum(nh, 1.e-100)), side='right')-1
    good = (ti >= 0) & (ti < SHAPE[1]) & (ni >= 0) & (ni < SHAPE[2])
    return ti * SHAPE[2] + ni, good


def scan(args):
    work, part = Path(args.work), args.part
    d = load_meta(work)
    parts = int(d['scan_parts'])
    assert 0 <= part < parts
    out = work / 'scan' / f'part_{part:04d}.npz'
    cutout = out.with_suffix('.h5')
    if completed(out, d['fingerprint']) and cutout.exists():
        with h5py.File(cutout, 'r') as f:
            assert f.attrs['fingerprint'] == str(d['fingerprint']) and f.attrs['complete']
        log(f'Reusing scan part {part}')
        return
    start0 = int(d['n_cells']) * part // parts
    end = int(d['n_cells']) * (part+1) // parts
    if args.limit:
        end = min(end, start0 + args.limit)
        out = work / 'pilot' / f'part_{part:04d}.npz'
        cutout = out.with_suffix('.h5')
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_h5 = cutout.with_suffix('.unsorted.h5')
    radii = d['r200'] * np.where(d['los_slot'] >= 0, 3., 2.)
    tree = cKDTree(d['pos'], boxsize=float(d['box']))
    m = np.zeros((2,) + SHAPE)
    eos, hi_mass = np.zeros_like(m), np.zeros_like(m)
    total = np.zeros((2, 18))
    offgrid = np.zeros_like(total)
    cell_counts = np.zeros_like(total, dtype=np.int64)
    conv = HFRAC * RHO_CGS * float(d['h'])**2 / PROTON * (1.+float(d['z']))**3
    nlos = len(d['los_indices'])
    field_types = {'slot': np.int32, 'cell_index': np.int64, 'pos': np.float32,
                   'density': np.float32, 'mass': np.float32, 'temp': np.float32,
                   'xhi': np.float32, 'eos': np.bool_}
    with h5py.File(SNAPSHOT, 'r') as f, h5py.File(temp_h5, 'w') as c:
        for key, dtype in field_types.items():
            tail = (3,) if key == 'pos' else ()
            c.create_dataset(key, shape=(0,)+tail, maxshape=(None,)+tail,
                             chunks=(65536,)+tail, dtype=dtype)
        gas = f['PartType0']
        for start in range(start0, end, args.chunk):
            stop = min(start+args.chunk, end)
            xyz = gas['IntCoordinates'][start:stop].astype(float) * (float(d['box'])/2.**32)
            ci, halo, delta = periodic_matches(xyz, d['pos'], radii, float(d['box']), tree, args.workers)
            if ci.size:
                rows, inv = np.unique(ci, return_inverse=True)
                fields = {key: read_rows(gas[key], start, stop, rows).astype(float)
                          for key in ('Masses', 'Density', 'InternalEnergy', 'HII_Fraction', 'StarFormationRate')}
                mass, density = fields['Masses'][inv], fields['Density'][inv]
                temp = fields['InternalEnergy'][inv] * TEMP_FACTOR
                is_eos = fields['StarFormationRate'][inv] > 0
                xhi = np.where(is_eos, 0., np.clip(1.-fields['HII_Fraction'][inv], 0., 1.))
                assert np.all(np.isfinite(mass)) and np.all(mass > 0)
                assert np.all(np.isfinite(density)) and np.all(density > 0)
                rfrac = np.linalg.norm(delta, axis=1) / d['r200'][halo]
                inside = rfrac <= 2.
                shell = (rfrac > 1.).astype(int)
                lb = d['lam_bin'][halo]
                ph, good = phase_indices(temp, density*conv)
                keep = inside & good
                flat = ((shell[keep]*18 + lb[keep])*SHAPE[1]*SHAPE[2] + ph[keep])
                for acc, weight in ((m, mass), (eos, mass*is_eos), (hi_mass, mass*xhi)):
                    acc.reshape(-1)[:] += np.bincount(flat, weights=weight[keep], minlength=acc.size)
                sb = shell[inside]*18 + lb[inside]
                total += np.bincount(sb, weights=mass[inside], minlength=36).reshape(2,18)
                cell_counts += np.bincount(sb, minlength=36).reshape(2,18)
                outside = inside & ~good
                offgrid += np.bincount(shell[outside]*18+lb[outside], weights=mass[outside], minlength=36).reshape(2,18)
                take = d['los_slot'][halo] >= 0
                values = dict(slot=d['los_slot'][halo[take]], cell_index=start+ci[take],
                              pos=delta[take], density=density[take], mass=mass[take],
                              temp=temp[take], xhi=xhi[take], eos=is_eos[take])
                nold, nnew = len(c['slot']), int(take.sum())
                for key, value in values.items():
                    c[key].resize(nold+nnew, axis=0)
                    c[key][nold:] = value
            if (start-start0)//args.chunk % 10 == 0:
                log(f'scan {part}: {stop-start0:,}/{end-start0:,} rows; {int(cell_counts.sum()):,} aperture matches; {len(c["slot"]):,} LOS cells')
    # Sort by sample slot once, so each LOS worker reads contiguous slabs.
    tmp_sorted = cutout.with_suffix('.tmp.h5')
    with h5py.File(temp_h5, 'r') as src, h5py.File(tmp_sorted, 'w') as dst:
        slots = src['slot'][:]
        order = np.argsort(slots, kind='stable')
        offsets = np.r_[0, np.cumsum(np.bincount(slots, minlength=nlos))]
        dst.create_dataset('offsets', data=offsets)
        for key in field_types:
            dst.create_dataset(key, data=src[key][:][order], compression='lzf')
        dst.attrs.update(fingerprint=str(d['fingerprint']), complete=True, start=start0, stop=end)
    tmp_sorted.replace(cutout)
    temp_h5.unlink()
    np.testing.assert_allclose(m.sum(axis=(-2,-1))+offgrid, total, rtol=2.e-12, atol=1.e-8)
    save_npz(out, fingerprint=d['fingerprint'], complete=not bool(args.limit),
             start=start0, stop=end, m_shell=m, eos_shell=eos, mhi_shell=hi_mass,
             mass_total=total, mass_offgrid=offgrid, cell_counts=cell_counts)
    log(f'Saved {out}; off-grid mass fraction {offgrid.sum()/max(total.sum(),1.e-100):.3e}')


def sphere_exit(origin, direction, radius):
    dot = np.einsum('ij,ij->i', origin, direction)
    return -dot + np.sqrt(np.maximum(dot*dot + radius**2 - np.sum(origin*origin, axis=1), 0.))


def integrate_rays(gas, origins, directions, weights, r200, length_to_cm,
                   density_to_nh, guard=3.):
    """Weighted shell columns and phase tallies; same rays for both radii."""
    tree = cKDTree(gas['pos'])
    radii = np.cbrt(3.*gas['mass']/gas['density']/(4.*np.pi))
    nh = gas['density'] * density_to_nh
    phase_idx, on_grid = phase_indices(gas['temp'], nh)
    limits = np.vstack([sphere_exit(origins, directions, r200),
                        sphere_exit(origins, directions, 2.*r200)])
    assert np.all(limits[0] >= 0) and np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(), 1., rtol=1.e-12)
    distance = np.zeros(len(origins))
    scalars = np.zeros((2, 4))  # NH, NHI, non-EoS T NH, non-EoS NH
    ph = np.zeros((2, 2, SHAPE[1]*SHAPE[2]))  # shell, species, phase
    offgrid = np.zeros((2, 2))
    max_nn_ratio = 0.
    tol = 1.e-11 * r200
    for iteration in range(MAX_STEPS):
        active = np.flatnonzero(distance < limits[1]-tol)
        if not active.size:
            break
        shell = (distance[active] >= limits[0, active]-tol).astype(int)
        startpos = origins[active] + directions[active]*distance[active,None]
        _, near = tree.query(startpos)
        step = np.maximum(.4*radii[near], r200/4000.)
        step = np.minimum(step, limits[shell, active]-distance[active])
        midpoint = startpos + .5*directions[active]*step[:,None]
        dd, cells = tree.query(midpoint)
        margin = guard*r200 - np.linalg.norm(midpoint, axis=1)
        if np.any(dd >= margin):
            raise RuntimeError('LOS gas guard does not guarantee nearest-cell coverage; enlarge extraction radius')
        max_nn_ratio = max(max_nn_ratio, float(np.max(dd/r200)))
        wnh = nh[cells]*step*length_to_cm*weights[active]
        wnhi = wnh*gas['xhi'][cells]
        ne = ~gas['eos'][cells]
        for k, value in enumerate((wnh, wnhi, wnh*gas['temp'][cells]*ne, wnh*ne)):
            scalars[:,k] += np.bincount(shell, weights=value, minlength=2)
        good = on_grid[cells]
        for species, value in enumerate((wnh, wnhi)):
            np.add.at(ph[:,species,:], (shell[good], phase_idx[cells[good]]), value[good])
            offgrid[:,species] += np.bincount(shell[~good], weights=value[~good], minlength=2)
        distance[active] += step
    else:
        raise RuntimeError(f'LOS integration did not finish within {MAX_STEPS} steps')
    np.testing.assert_allclose(ph.sum(axis=-1)+offgrid, scalars[:,:2], rtol=5.e-11, atol=1.e-15)
    return scalars, ph.reshape(2,2,SHAPE[1],SHAPE[2]), offgrid, iteration, max_nn_ratio


_TRACE = {}


def _trace_init():
    _TRACE['file'] = h5py.File(SNAPSHOT, 'r')


def _trace_one(slot):
    import sys
    sys.path.insert(0, str(ROOT / 'code/analysis'))
    from compute_group_uv_luminosity import cosmic_time_gyr, bilinear_lookup
    d = _TRACE['meta']
    halo = int(d['los_indices'][slot])
    gid = int(d['gids'][halo])
    lo, hi = _TRACE['offsets'][slot-_TRACE['first']:slot-_TRACE['first']+2]
    gas = {key: value[lo:hi] for key, value in _TRACE['gas'].items()}
    if not len(gas['pos']):
        raise RuntimeError(f'No gas in the complete scan for halo {gid}')
    p4 = _TRACE['file']['PartType4']
    o, n = int(d['star_offset'][halo]), int(d['star_count'][halo])
    aform = p4['GFM_StellarFormationTime'][o:o+n].astype(float)
    pos = p4['IntCoordinates'][o:o+n].astype(float)*(float(d['box'])/2.**32)-d['pos'][halo]
    pos -= float(d['box'])*np.rint(pos/float(d['box']))
    real = (aform > 0) & (np.linalg.norm(pos,axis=1) < d['r200'][halo])
    if not real.any():
        return slot, None
    initial = p4['GFM_InitialMass'][o:o+n].astype(float)[real] * 1.e10/float(d['h'])
    metal = p4['GFM_Metallicity'][o:o+n].astype(float)[real]
    scale = 1./(1.+float(d['z']))
    ages = np.maximum(cosmic_time_gyr(scale)-cosmic_time_gyr(aform[real]), 1.e-4)
    luminosity = bilinear_lookup(np.log10(ages*1.e9), metal, *_TRACE['grid'])*initial
    if not np.isfinite(luminosity).all() or luminosity.sum() <= 0:
        raise RuntimeError(f'Invalid stellar luminosities for halo {gid}')
    rng = np.random.default_rng(np.random.SeedSequence([SEED, gid]))
    draws = rng.choice(len(luminosity), NDRAW, replace=True, p=luminosity/luminosity.sum())
    unique, counts = np.unique(draws, return_counts=True)
    origins = np.repeat(pos[real][unique], NRAY, axis=0)
    directions = rng.normal(size=origins.shape)
    directions /= np.linalg.norm(directions,axis=1)[:,None]
    weights = np.repeat(counts.astype(float), NRAY)/(NDRAW*NRAY)
    result = integrate_rays(gas, origins, directions, weights, float(d['r200'][halo]),
                            scale/float(d['h'])*KPC_CM,
                            HFRAC*RHO_CGS*float(d['h'])**2/PROTON/scale**3)
    return slot, result


def trace(args):
    import multiprocessing as mp
    import sys
    sys.path.insert(0, str(ROOT / 'code/analysis'))
    from compute_group_uv_luminosity import build_bpass_tables
    work, part = Path(args.work), args.part
    d = load_meta(work)
    parts = int(d['los_parts'])
    assert 0 <= part < parts
    out = work / 'los' / f'part_{part:04d}.npz'
    if completed(out, d['fingerprint']):
        log(f'Reusing LOS part {part}')
        return
    n = len(d['los_indices'])
    first, last = n*part//parts, n*(part+1)//parts
    collected = {k: [] for k in ('pos','density','mass','temp','xhi','eos')}
    slots = []
    for j in range(int(d['scan_parts'])):
        p = work / 'scan' / f'part_{j:04d}'
        assert completed(p.with_suffix('.npz'), d['fingerprint'])
        with h5py.File(p.with_suffix('.h5'),'r') as f:
            assert f.attrs['fingerprint'] == str(d['fingerprint']) and f.attrs['complete']
            offsets = f['offsets'][first:last+1]
            a,b = int(offsets[0]),int(offsets[-1])
            slots.append(f['slot'][a:b])
            for k in collected:
                collected[k].append(f[k][a:b])
    slots = np.concatenate(slots)
    order = np.argsort(slots,kind='stable')
    gas = {k: np.concatenate(v)[order] for k,v in collected.items()}
    offsets = np.r_[0,np.cumsum(np.bincount(slots-first,minlength=last-first))]
    grid = build_bpass_tables()
    _TRACE.update(meta=d, first=first, gas=gas, offsets=offsets, grid=(grid[0],grid[1],grid[3]))
    ph = np.zeros((2,2)+SHAPE)
    ph_off = np.zeros((2,2,18))
    counts = np.zeros(18,dtype=int)
    rows, success, diagnostics = [],[],[]
    log(f'LOS part {part}: {last-first} halos, {len(slots):,} guard cells')
    with mp.get_context('fork').Pool(args.workers, initializer=_trace_init) as pool:
        for slot,result in pool.imap_unordered(_trace_one,range(first,last)):
            halo = int(d['los_indices'][slot])
            lb = int(d['lam_bin'][halo])
            if result is None:
                rows.append((slot, np.zeros((2,4))))
                success.append((slot,False))
                continue
            scalar,cube,off,steps,max_nn = result
            rows.append((slot,scalar))
            success.append((slot,True))
            diagnostics.append((steps,max_nn))
            counts[lb] += 1
            ph[:,:,lb] += cube
            ph_off[:,:,lb] += off
            if len(rows)%20 == 0:
                log(f'LOS part {part}: {len(rows)}/{last-first} done')
    rows.sort(key=lambda x:x[0])
    success.sort()
    row_slots = np.array([r[0] for r in rows])
    scalar = np.stack([r[1] for r in rows])
    good = np.array([r[1] for r in success])
    np.testing.assert_array_equal(row_slots,np.arange(first,last))
    save_npz(out, fingerprint=d['fingerprint'], complete=True, slots=row_slots,
             success=good, scalar_shell=scalar, ph_shell=ph, ph_offgrid=ph_off,
             n_halo=counts, diagnostics=np.asarray(diagnostics))
    log(f'Saved {out}; {good.sum()}/{len(good)} source-bearing halos')


def merge(args):
    work = Path(args.work)
    d = load_meta(work)
    mass = {k: None for k in ('m_shell','eos_shell','mhi_shell','mass_total','mass_offgrid','cell_counts')}
    expected = 0
    for j in range(int(d['scan_parts'])):
        p = work / 'scan' / f'part_{j:04d}.npz'
        assert completed(p,d['fingerprint']), p
        with np.load(p) as s:
            assert int(s['start']) == expected
            expected = int(s['stop'])
            for k in mass:
                mass[k] = s[k].copy() if mass[k] is None else mass[k]+s[k]
    assert expected == int(d['n_cells'])
    np.testing.assert_allclose(mass['m_shell'].sum(axis=(-2,-1))+mass['mass_offgrid'],
                               mass['mass_total'],rtol=2.e-11)
    assert np.all(mass['mhi_shell'] <= mass['m_shell']-mass['eos_shell']+1.e-8)
    ph,off,counts = np.zeros((2,2)+SHAPE),np.zeros((2,2,18)),np.zeros(18,int)
    slots,scalars,success = [],[],[]
    for j in range(int(d['los_parts'])):
        p = work/'los'/f'part_{j:04d}.npz'
        assert completed(p,d['fingerprint']),p
        with np.load(p) as s:
            ph += s['ph_shell']
            off += s['ph_offgrid']
            counts += s['n_halo']
            slots.append(s['slots'])
            scalars.append(s['scalar_shell'])
            success.append(s['success'])
    slots,scalars,success = np.concatenate(slots),np.concatenate(scalars),np.concatenate(success)
    np.testing.assert_array_equal(slots,np.arange(len(d['los_indices'])))
    assert success.mean() >= .95, f'Only {success.mean():.1%} of LOS targets contain an eligible source'
    assert np.all(counts >= 20)
    assert np.all(scalars[:,:,:2] >= 0)
    by_bin = d['lam_bin'][d['los_indices']]
    for b in range(18):
        np.testing.assert_allclose(ph[:,:,b].sum(axis=(-2,-1))+off[:,:,b],
                                   scalars[by_bin==b,:,:2].sum(axis=0),rtol=1.e-10,atol=1.e-10)
    result = {**d,**mass,'ph_shell':ph,'ph_offgrid':off,'ph_nhalo':counts,
              'los_scalar_shell':scalars,'los_success':success,'complete':True}
    path = work/'phase_2r200_snap121.npz'
    save_npz(path,**result)
    log(f'Validated and saved {path}; off-grid mass {mass["mass_offgrid"].sum()/mass["mass_total"].sum():.3e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','scan','trace','merge'))
    parser.add_argument('--work',type=Path,default=DEFAULT_WORK)
    parser.add_argument('--part',type=int,default=0)
    parser.add_argument('--scan-parts',type=int,default=128)
    parser.add_argument('--los-parts',type=int,default=64)
    parser.add_argument('--chunk',type=int,default=2000000)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--limit',type=int,default=0,help='Pilot scan row cap; cannot form a complete production shard')
    args=parser.parse_args()
    globals()[args.stage](args)


if __name__=='__main__':
    main()
