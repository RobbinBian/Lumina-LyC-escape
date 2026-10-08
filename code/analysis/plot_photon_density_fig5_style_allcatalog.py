#!/usr/bin/env python3
"""All-merged-catalog variant of the fig5-style photon-density plot."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.colors as mcolors
import numpy as np
import plot_photon_density_fig5_style as base
from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm


# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
ALL_MERGED_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

FIXED_REDSHIFT_ANCHORS = (
    (121, "#111111"),
    (97, "#c44c24"),
    (92, "#cf4c2a"),
    (80, "#d89c27"),
    (74, "#84af25"),
    (57, "#2f9e44"),
    (48, "#00a1a7"),
    (36, "#3182bd"),
    (24, "#6a3d9a"),
)


def fixed_redshift_colormap(stats):
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def main() -> None:
    base.SNAPS = ALL_MERGED_SNAPS
    base.redshift_colormap = fixed_redshift_colormap
    base.CACHE = base.CACHE_DIR / "photon_density_fig5_style_ndot_allcatalog_no086_v1_all15.npz"
    base.OUTPATH = base.OUT_DIR / "fig5_style_photon_density_merged_allcatalog.png"
    out = base.plot(force=False, paper_style=True)

    text_dir = Path("/orcd/home/002/yuanbian/project/LyC/text/fig")
    text_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        src = out.with_suffix(f".{ext}")
        dst = text_dir / src.name
        shutil.copy2(src, dst)
        print(f"[copy] {dst}", flush=True)


if __name__ == "__main__":
    main()
