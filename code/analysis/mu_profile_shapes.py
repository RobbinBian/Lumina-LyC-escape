#!/usr/bin/env python3
"""
Mu profile shape analysis for massive halos.
Classifies f_esc(cos theta) angular profiles into Bowl/Dome/Rising/Falling/Flat.
"""

import h5py
import hdf5plugin  # noqa
import numpy as np
import glob
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

DTM_DIR = '/home/yuanbian/orcd/pool/LyC/catalogs_newgc/partial_snap121_dtm'
OUT_PLOT = '/home/yuanbian/project/LyC/figures/mu_profile_shapes_snap121.png'
N_MU_BINS = 100


def classify_shape(profile_norm):
    """
    Classify normalized f_esc(mu) profile into shape type.

    profile_norm: f_esc(mu) / mean(f_esc), shape (N_MU_BINS,)

    Uses simple geometric descriptors:
      slope = profile[end] - profile[start]       (positive = Rising)
      curv  = profile[mid] - (profile[start]+profile[end])/2
                                                   (negative = Bowl, positive = Dome)
    """
    variation = profile_norm.std()
    if variation < 0.05:
        return 'Flat'

    N = len(profile_norm)
    start = profile_norm[:N//5].mean()
    end   = profile_norm[-N//5:].mean()
    mid   = profile_norm[2*N//5:3*N//5].mean()

    slope = end - start
    curv  = mid - (start + end) / 2   # negative = Bowl, positive = Dome

    # Classify: curvature dominates if it's larger than half the slope magnitude
    if abs(curv) > 0.5 * abs(slope):
        if curv < -0.05:
            return 'Bowl'
        elif curv > 0.05:
            return 'Dome'
        # small curv + small slope → Flat-ish; keep as Bowl/Dome based on sign
        return 'Bowl' if curv <= 0 else 'Dome'
    else:
        return 'Rising' if slope > 0 else 'Falling'


def read_massive_mu(dtm_dir, max_files=None):
    """
    Read mu profiles and f_esc for massive halos from consolidated partial catalogs.
    Returns arrays: mu_profiles (N, 100), fesc (N,), gids (N,)
    """
    # Use consolidated files (4-digit task_id only: partial_XXXX.hdf5 with no batch suffix)
    all_files = sorted(glob.glob(os.path.join(dtm_dir, 'partial_????.hdf5')))
    if max_files:
        all_files = all_files[:max_files]

    mu_list, fesc_list, gid_list = [], [], []

    for fp in all_files:
        try:
            with h5py.File(fp, 'r') as f:
                if 'mu' not in f or 'massive_gid' not in f:
                    continue
                mu = f['mu'][:]             # (n_massive, 100)
                massive_gids = f['massive_gid'][:]
                gids = f['gid'][:]
                fesc = f['f_esc'][:]

                if len(massive_gids) == 0 or mu.shape[1] != N_MU_BINS:
                    continue

                # Map massive_gid -> f_esc
                gid_to_idx = {int(g): i for i, g in enumerate(gids)}
                for i, mgid in enumerate(massive_gids):
                    idx = gid_to_idx.get(int(mgid))
                    if idx is not None:
                        mu_list.append(mu[i])
                        fesc_list.append(fesc[idx])
                        gid_list.append(mgid)
        except Exception as e:
            print(f'[WARN] {fp}: {e}')
            continue

    if not mu_list:
        raise RuntimeError('No massive halo mu data found')

    return np.array(mu_list), np.array(fesc_list), np.array(gid_list)


def main():
    os.makedirs(os.path.dirname(OUT_PLOT), exist_ok=True)

    print('Reading mu profiles from consolidated partial catalogs...')
    mu_all, fesc_all, gid_all = read_massive_mu(DTM_DIR)
    N = len(mu_all)
    print(f'Total massive halos with mu data: {N}')

    # Normalize profiles by each halo's mean f_esc(mu)
    mu_mean = mu_all.mean(axis=1, keepdims=True)
    mu_norm = np.where(mu_mean > 0, mu_all / mu_mean, np.ones_like(mu_all))

    # mu bin centers (0 to 1)
    x = np.linspace(0, 1, N_MU_BINS)

    # Classify each halo
    shape_labels = np.array([classify_shape(mu_norm[i]) for i in range(N)])
    shape_types = ['Bowl', 'Dome', 'Rising', 'Falling', 'Flat']
    colors = {'Bowl': '#4C72B0', 'Dome': '#DD8452', 'Rising': '#55A868',
              'Falling': '#C44E52', 'Flat': '#8172B3'}

    counts = {s: np.sum(shape_labels == s) for s in shape_types}
    print('Shape distribution:')
    for s, c in counts.items():
        print(f'  {s}: {c} ({100*c/N:.1f}%)')

    # -------------------------------------------------------------------------
    # Figure layout
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.0)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # --- Panel 1: Pie chart ---
    pie_labels = [f'{s}\n({counts[s]})' for s in shape_types]
    pie_sizes = [counts[s] for s in shape_types]
    pie_colors = [colors[s] for s in shape_types]
    ax1.pie(pie_sizes, labels=pie_labels, colors=pie_colors,
            autopct='%1.0f%%', startangle=90, textprops={'fontsize': 9})
    ax1.set_title('Mu profile shape distribution', fontsize=11)

    # --- Panel 2: Median normalized profiles ---
    for s in shape_types:
        mask = shape_labels == s
        if mask.sum() == 0:
            continue
        median_profile = np.median(mu_norm[mask], axis=0)
        ax2.plot(x, median_profile, color=colors[s], label=s, lw=1.5)

    ax2.axhline(1.0, color='gray', lw=0.8, ls='--')
    ax2.set_xlabel(r'$\mu = \cos\theta$', fontsize=11)
    ax2.set_ylabel(r'$f_{\rm esc}(\mu) \,/\, \langle f_{\rm esc} \rangle$', fontsize=11)
    ax2.set_title('Median normalized profile by shape type', fontsize=11)
    ax2.legend(fontsize=9)
    ax2.set_xlim(0, 1)

    # --- Panel 3: Box plot of f_esc by shape ---
    fesc_by_shape = [fesc_all[shape_labels == s] for s in shape_types]
    bp = ax3.boxplot(fesc_by_shape, labels=shape_types, patch_artist=True,
                     showfliers=True, flierprops=dict(marker='o', ms=3, alpha=0.5))
    for patch, s in zip(bp['boxes'], shape_types):
        patch.set_facecolor(colors[s])
        patch.set_alpha(0.7)
    ax3.set_ylabel(r'$\langle f_{\rm esc} \rangle$', fontsize=11)
    ax3.set_title(r'$f_{\rm esc}$ by mu-profile shape', fontsize=11)

    fig.suptitle(f'snap=121 (z=5.19), N={N} massive halos', fontsize=12, y=1.01)
    fig.savefig(OUT_PLOT, dpi=150, bbox_inches='tight')
    print(f'Saved: {OUT_PLOT}')


if __name__ == '__main__':
    main()
