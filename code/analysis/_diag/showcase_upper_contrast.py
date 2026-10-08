"""Measure upper-row temporal variation before choosing display limits."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_showcase_slab_multiz import CACHE_DIR, DEFAULT_SNAPS, block_reduce


def main():
    reference = None
    quantiles = [1, 5, 10, 16, 50, 84, 90, 95, 99, 99.5]
    print('Quantiles:', quantiles, flush=True)
    for snap in DEFAULT_SNAPS:
        with np.load(CACHE_DIR / f'showcase_slab_snap{snap:03d}_dtm.npz') as c:
            factor = int(c['npix']) // 2048
            gas = block_reduce(c['grid_m'], factor)
            escaped = block_reduce(c['grid_nesc'], factor)
            box, depth, z = (float(c[k]) for k in ('boxsize', 'depth', 'redshift'))
        with open(CACHE_DIR / f'box_means_snap{snap:03d}_dtm.json') as fh:
            means = json.load(fh)['means']
        n = gas.shape[0]
        gas /= means['gas_density_code'] * (box / n)**2 * depth
        voxel_cmpc3 = (box / 1000 / means['hubble'] / n)**2 * depth / 1000 / means['hubble']
        escaped = gaussian_filter(escaped, 2) / voxel_cmpc3 / means['escaped_emissivity']
        fields = {'gas': gas, 'emissivity': escaped}
        print(f'Snapshot {snap}, z={z:.6f}', flush=True)
        for key, field in fields.items():
            print(key, 'quantiles', np.percentile(field, quantiles).tolist(), flush=True)
            limits = [(0.6, 1.8), (0.65, 1.65)] if key == 'gas' else [(0.01, 20), (0.03, 10)]
            for lo, hi in limits:
                print(key, 'limits', [lo, hi], 'area fractions below/above',
                      [float(np.mean(field < lo)), float(np.mean(field > hi))],
                      'quantity fractions below/above',
                      [float(field[field < lo].sum() / field.sum()),
                       float(field[field > hi].sum() / field.sum())], flush=True)
        if reference is None:
            reference = {key: value.copy() for key, value in fields.items()}
        if snap == DEFAULT_SNAPS[-1]:
            for key, field in fields.items():
                start = reference[key]
                keep = (field > 0) & (start > 0)
                if key == 'emissivity':
                    keep &= (field > 0.01) & (start > 0.01)
                ratio = field[keep] / start[keep]
                difference = field[keep] - start[keep]
                print(key, 'endpoint ratio p16/p50/p84', np.percentile(ratio, [16, 50, 84]).tolist(),
                      'difference p16/p50/p84', np.percentile(difference, [16, 50, 84]).tolist(),
                      'fraction retained', float(keep.mean()), flush=True)


if __name__ == '__main__':
    main()
