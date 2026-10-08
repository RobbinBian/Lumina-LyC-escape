"""Prepare isolated, disjoint tasks from the verified missing-RT inventory."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def identity(path):
    path = Path(path).resolve()
    s = path.stat()
    return dict(path=str(path), inode=s.st_ino, size_bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def split_targets(targets, counts, pilots=(), bulk_size=1024, large_threshold=3000):
    if bulk_size < 1 or large_threshold < 1:
        raise ValueError('Task sizes must be positive')
    tasks = []
    remaining = {}
    for snap, values in targets.items():
        values = np.asarray(values, dtype=np.int64)
        stars = np.asarray(counts[snap], dtype=np.int64)
        if values.ndim != 1 or stars.shape != values.shape or np.any(values < 0):
            raise ValueError('Invalid GIDs or star counts')
        if np.unique(values).size != values.size or np.any(stars < 1):
            raise ValueError('Duplicate GIDs or nonpositive star counts')
        remaining[snap] = dict(zip(values.tolist(), stars.tolist()))

    def add(snap, gids, group):
        tasks.append(dict(index=len(tasks), snap=int(snap), gids=[int(g) for g in gids],
                          group=group, n_parallel=4 if group == 'bulk' else 1,
                          checkpoint_every=20 if group == 'bulk' else 1))

    for snap, gid, group in pilots:
        if snap not in remaining or gid not in remaining[snap] or not group.startswith('pilot_'):
            raise ValueError('Pilot must be a distinct authorized missing halo')
        add(snap, [gid], group)
        del remaining[snap][gid]
    for snap in sorted(remaining, reverse=True):
        small = []
        for gid, nstar in sorted(remaining[snap].items()):
            if nstar >= large_threshold:
                add(snap, [gid], 'large')
            else:
                small.append(gid)
        for start in range(0, len(small), bulk_size):
            add(snap, small[start:start + bulk_size], 'bulk')
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--storage', type=Path, required=True)
    args = ap.parse_args()
    campaign, storage = args.campaign.resolve(), args.storage.resolve()
    inventory_dir = ROOT / 'figures/rt_recovery_20260910'
    inventory = json.loads((inventory_dir / 'inventory_current.json').read_text())
    audit = ROOT / 'figures/halo_selection_verification_20260909'
    inputs, targets, counts = [], {}, {}
    for row in inventory['snapshots']:
        for cat in row['catalogs'].values():
            previous = cat['file']
            now = identity(previous['path'])
            if any(now[k] != previous[k] for k in ('inode', 'size_bytes', 'mtime_ns')):
                raise RuntimeError(f'Catalogue changed since audit: {now["path"]}')
            inputs.append(now)
        snap = row['snap']
        ids = np.load(inventory_dir / f'inventory_{snap:03d}_dtm_still_missing.npy')
        other = np.load(inventory_dir / f'inventory_{snap:03d}_dustfree_still_missing.npy')
        if not np.array_equal(ids, other):
            raise RuntimeError(f'Model membership differs at snapshot {snap}')
        if not ids.size:
            continue
        with np.load(audit / f'reconciliation_{snap:03d}_dtm_residual_realstars.npz') as c:
            order = np.argsort(c['gid'])
            gids, stars = c['gid'][order], c['n_star'][order]
            at = np.searchsorted(gids, ids)
            if np.any(at >= len(gids)) or not np.array_equal(gids[at], ids):
                raise RuntimeError(f'Missing census metadata at snapshot {snap}')
            counts[snap] = stars[at]
        targets[snap] = ids
    pilot_small = int(targets[86][np.argmin(counts[86])])
    tasks = split_targets(targets, counts, [(86, pilot_small, 'pilot_small'), (121, 7477, 'pilot_massive')])
    for snap, wanted in targets.items():
        assigned = np.concatenate([t['gids'] for t in tasks if t['snap'] == snap])
        if not np.array_equal(np.sort(assigned), np.sort(wanted)):
            raise RuntimeError(f'Task partition mismatch at snapshot {snap}')

    campaign.mkdir(parents=True, exist_ok=False)
    storage.mkdir(parents=True, exist_ok=False)
    for name in ('tables', 'tasks', 'logs', 'validation'):
        (campaign / name).mkdir()
    for name in ('catalogs', 'output', 'ics', 'configs'):
        (storage / name).mkdir()
    for snap, ids in targets.items():
        np.save(campaign / 'tables' / f'runlist_snap{snap:03d}.npy', ids)
    for task in tasks:
        path = campaign / 'tasks' / f'task_{task["index"]:04d}.npy'
        np.save(path, np.asarray(task['gids'], dtype=np.int64))
        task['gid_file'] = str(path)
        task['gid_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    assets = [Path('/home/yuanbian/colt/colt_nompi'), ROOT / 'config-ion-eq-RHD-template.yaml',
              ROOT / 'colt_tables/bpass-spectra-bin-imf_chab100.hdf5',
              ROOT / 'colt_tables/MW_WeingartnerDraine.hdf5',
              ROOT / 'code/pipeline/pipeline_halo.py', ROOT / 'code/pipeline/config.py',
              ROOT / 'code/pipeline/run_recovery_campaign_task.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), campaign=str(campaign),
                    storage=str(storage), pipeline=str(ROOT / 'code/pipeline/pipeline_halo.py'),
                    colt_exe=str(assets[0]), simpath=str(ROOT / 'simtree/above'),
                    input_catalogues=inputs, runtime_assets=[identity(p) for p in assets],
                    total_halos=sum(len(x) for x in targets.values()),
                    counts_by_snapshot={str(s):len(x) for s,x in targets.items()}, tasks=tasks)
    (campaign / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for group in ('pilot_small', 'pilot_massive', 'large', 'bulk'):
        selected = [t for t in tasks if t['group'] == group]
        print(group, 'tasks', len(selected), 'halos', sum(len(t['gids']) for t in selected), flush=True)
    print('Manifest:', campaign / 'manifest.json', flush=True)


if __name__ == '__main__':
    main()
