#!/usr/bin/env python3
"""Build COLT ray-traced projections for the two fig00b showcase halos.

Aaron's suggestion: render the two zoom panels of fig00b_showcase_neutral_island
from COLT's ray-based `!projections` module rather than from SPH-kernel Halpha
surface brightness maps built out of the particles directly.  Follows
  candidates/jobs_tree/config-proj.yaml       (the projections job)
  candidates/repack/healpix/plot-images.py    (the HI + n_H rendering)
in astrosmith/colt-thesan-zooms.

The projection pair [x_HI, n_H] gives two maps per camera,

  proj_nH_sum   H column density along each ray     -> image opacity
  proj_xHI_nH   n_H-weighted neutral fraction       -> image colour

which is the encoding used for the THESAN-Zooms HI panels: ionized gas reads
blue, neutral gas reads orange, and the brightness follows the gas column.

Stage 1 builds one IC per halo, stage 2 writes one config per halo.  Running
COLT is left to fig00b_projections.slurm.

Usage:
  python make_fig00b_projections.py --snap 111 --gids 340031 270179
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from build_ics import build_ic_for_halo  # noqa: E402
from config import RMAX_FACTOR, get_simpath  # noqa: E402


ROOT = PIPELINE_DIR.parents[1]
WORK_DIR = Path("/home/yuanbian/orcd/pool/LyC/fig00b_proj")
ICS_DIR = WORK_DIR / "ics"
OUTPUT_DIR = WORK_DIR / "output"
CONFIG_DIR = ROOT / "run_configs_fig00b_proj"

# The two halos marked in fig00b, read off
# figures/modern_astrophysics_series/fig00b_..._summary.txt:
#   high  gid 340031  f_esc = 0.135
#   low   gid 270179  f_esc = 0.028
DEFAULT_SNAP = 111
DEFAULT_GIDS = (340031, 270179)

# Matches the 150 ckpc zoom panels the SPH version drew, so the shared scale
# bar in the figure stays valid and the two halos remain directly comparable.
IMAGE_WIDTH_CMPC = 0.150
N_PIXELS = 512


CONFIG_TEMPLATE = """--- !projections              # Ray-based projections module

# fig00b showcase halo {tag}.  Written by make_fig00b_projections.py; edit that
# script rather than this file, it is regenerated.

init_file: {ic_path}

output_dir: {output_dir}
output_base: {output_base}

cosmological: true            # Indicates whether the simulation is cosmological
use_internal_energy: true     # Derive T from e_int for the temperature quadrant

# One pair per quadrant of the zoom panels.  COLT also writes the weight sums,
# so [x_HI, n_H] yields both the neutral fraction and the hydrogen column, and
# tau_LyC = sigma_HI * x_HI * N_H follows from the two.
field_weight_pairs:
  - [x_HI, n_H]               # -> proj_xHI_nH, proj_nH_sum : tau_LyC
  - [T, mass]                 # -> photoionization heating, the ionized bubble
  - [Z, mass]                 # -> metals, tracing outflows
  - [x_HeII, n_He]            # -> helium ionization, hardness of the field

poly_cameras: eight           # Eight optimally distributed viewing directions
image_width_cMpc: {image_width_cMpc}      # Matches the 150 ckpc SPH panels
n_pixels: {n_pixels}                 # Number of image pixels
"""


def build_ics(snap: int, gids: tuple[int, ...], force: bool = False) -> dict[int, Path]:
    simpath = get_simpath(snap)
    ICS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[int, Path] = {}
    for gid in gids:
        dest = ICS_DIR / f"snap{snap:03d}" / f"colt_{snap:03d}_g{gid}.hdf5"
        if dest.exists() and not force:
            print(f"[ic] snap{snap:03d} g{gid}: exists, {dest}", flush=True)
            paths[gid] = dest
            continue
        print(f"[ic] snap{snap:03d} g{gid}: building from {simpath}", flush=True)
        result = build_ic_for_halo(
            simpath=simpath,
            snap=snap,
            gid=gid,
            ics_dir=str(ICS_DIR),
            rmax_factor=RMAX_FACTOR,
            verbose=True,
        )
        if result is None:
            raise RuntimeError(f"IC build returned nothing for snap{snap:03d} g{gid}")
        paths[gid] = Path(result)
        print(f"[ic] snap{snap:03d} g{gid}: wrote {result}", flush=True)
    return paths


def write_configs(
    snap: int,
    ic_paths: dict[int, Path],
    tags: dict[int, str],
    image_width_cmpc: float = IMAGE_WIDTH_CMPC,
    suffix: str = "",
) -> list[Path]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for gid, ic_path in ic_paths.items():
        output_base = f"fig00b_proj_s{snap:03d}_g{gid}{suffix}"
        text = CONFIG_TEMPLATE.format(
            tag=tags.get(gid, str(gid)),
            ic_path=ic_path,
            output_dir=OUTPUT_DIR,
            output_base=output_base,
            image_width_cMpc=image_width_cmpc,
            n_pixels=N_PIXELS,
        )
        path = CONFIG_DIR / f"config_{output_base}.yaml"
        path.write_text(text)
        written.append(path)
        print(f"[config] {path}", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, default=DEFAULT_SNAP)
    parser.add_argument("--gids", type=int, nargs="+", default=list(DEFAULT_GIDS))
    parser.add_argument("--force", action="store_true", help="Rebuild ICs that already exist.")
    parser.add_argument(
        "--image-width-cmpc",
        type=float,
        default=IMAGE_WIDTH_CMPC,
        help=(
            "Field of view. The IC only holds gas out to rmax_factor * R200, so "
            "roughly 0.55 cMpc is the ceiling for these two halos."
        ),
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Appended to output_base, e.g. _wide, so variants do not overwrite each other.",
    )
    args = parser.parse_args()

    gids = tuple(int(g) for g in args.gids)
    tags = {gid: tag for gid, tag in zip(DEFAULT_GIDS, ("high", "low"))}
    ic_paths = build_ics(args.snap, gids, force=args.force)
    write_configs(
        args.snap,
        ic_paths,
        tags,
        image_width_cmpc=float(args.image_width_cmpc),
        suffix=args.suffix,
    )
    print("[done] run fig00b_projections.slurm next", flush=True)


if __name__ == "__main__":
    main()
