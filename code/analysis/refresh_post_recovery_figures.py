#!/usr/bin/env python3
"""Explicit, restartable manuscript refresh after the September RT recovery."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "code/analysis"
REPORT = ROOT / "figures/post_recovery_refresh_20260920"
CACHE = ROOT / "figures/_intermediate_cache/modern_astrophysics_series"
CAT = Path("/orcd/pool/008/yuanbian/LyC/catalogs_newgc")
REC = Path("/orcd/pool/008/yuanbian/LyC/rt_recovery_20260918_merge/corrected")
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHANGED = (66, 74, 86, 92, 102, 106, 111, 116, 121)
FIGURES = {
    "structure": ["fig08_mstar_halo_number_density", "fig08c_mstar_mhalo_relation_facets"],
    "emissivity": ["fig01b_global_emissivity_overview_haloonly", "figA_outside_source_sensitivity", "figA_outside_source_sensitivity_by_mass", "fig15_reionization_consistency"],
    "absorption": ["fig01c_global_absorption_channels"],
    "dust": ["fig14_dust_comparison_summary", "fig14b_dust_channel_share_by_mass"],
    "sweep": ["fig06c_property_escape_sweep_grid_mhalo_only"],
    "concentration": ["fig19_budget_concentration"],
    "fig56": ["fig5_style_photon_density_catalog", "fig6_style_photon_percentiles_catalog"],
    "uv": ["fig_muv_xiion_observational_axis", "fig20_muv_budget_truncation_with_mhalo_full"],
    "atlas": ["fig08b_mstar_ndot_density_atlas", "fig08c_mhalo_ndot_density_atlas", "fig08d_sfr_ndot_density_atlas"],
    "photon_density": ["fig5_style_photon_density_merged_allcatalog"],
    "fesc_distribution": ["fig09c_fesc_distribution"],
    "bh": ["fig21c_bh_activity_fesc_massgrid", "fig21f_bh_activity_fesc_violin_massgrid"],
    "environment": ["fig22_env_ratio_curves"],
    "spectra": ["fig07p_band_resolved_escape"],
    "angular": ["mu_profile_shape_multiredshift"],
    "sightline": ["fig16_sightline_bias_v2"],
    "showcase": ["fig00_showcase_slab_multiz_box_normalized"],
    "source_plot": ["fig_source_property_density"],
}
TASKS = tuple(k for k in FIGURES if k != "source_plot")


def identity(path):
    path = Path(path)
    s = path.stat()
    return dict(path=str(path), size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def run(script, *args):
    command = [sys.executable, str(HERE / script), *map(str, args)]
    print("[run]", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=HERE)


def module(name):
    return importlib.import_module(name)


def remove_generated(path):
    path = Path(path)
    if not path.resolve().is_relative_to((ROOT / "figures").resolve()):
        raise ValueError(f"Not a figure cache: {path}")
    if path.exists():
        print(f"[invalidate] {path}", flush=True)
        path.unlink()


def merge_rows(old, new, gids):
    """Keep verified unchanged rows, inserting recovered rows in production order."""
    if old.keys() != new.keys():
        raise ValueError("Recovered source cache schema differs from existing cache")
    all_ids = np.concatenate((old["gid"], new["gid"]))
    order = np.argsort(all_ids)
    if np.any(np.diff(all_ids[order]) <= 0):
        raise ValueError("Duplicate GIDs in source-cache union")
    loc = np.searchsorted(all_ids[order], gids)
    if all_ids.size != gids.size or np.any(loc >= all_ids.size):
        raise ValueError("Source-cache union does not cover the production catalogue")
    np.testing.assert_array_equal(all_ids[order][loc], gids)
    result = {}
    for key in old:
        a, b = old[key], new[key]
        if a.ndim == 0:
            np.testing.assert_allclose(a, b)
            result[key] = a
        else:
            if len(a) != len(old["gid"]) or len(b) != len(new["gid"]):
                raise ValueError(f"Not a per-halo column: {key}")
            result[key] = np.concatenate((a, b), axis=0)[order[loc]]
    return result


def refresh_source(snap):
    # Publication revalidated all original science arrays as unchanged. Only
    # recovered blocks need new stellar reductions and particle-position joins.
    with h5py.File(CAT / f"ion_{snap:03d}_dustfree.hdf5", "r") as f:
        gids = f["gid"][:]
    out_dir = REPORT / "recovered_source_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("build_full_source_property_cache", "build_full_rsrc_cache"):
        m = module(name)
        stem = "full_source_props" if "property" in name else "full_rsrc"
        dest = CACHE / f"{stem}_snap{snap:03d}_dustfree_v1.npz"
        with np.load(dest) as f:
            old = dict(f)
        if np.array_equal(old["gid"], gids):
            print(f"[already covered] {dest.name}", flush=True)
            continue
        m.CATALOG_DIR = REC
        m.OUT_DIR = out_dir
        recovered = m.build(snap, "dustfree", force=True)
        with np.load(recovered) as f:
            new = dict(f)
        result = merge_rows(old, new, gids)
        temp = dest.with_suffix(".refresh.npz")
        np.savez_compressed(temp, **result)
        temp.replace(dest)
        print(f"[source union] {dest.name}: {len(old['gid']):,} + {len(new['gid']):,} = {len(gids):,}", flush=True)


def refresh_slab():
    from make_showcase_slab import get_simpath
    from showcase_box_means import photon_rates
    m = module("plot_showcase_slab_multiz")
    for snap in m.DEFAULT_SNAPS:
        path = m.CACHE_DIR / f"showcase_slab_snap{snap:03d}_dtm.npz"
        with np.load(path) as f:
            data = dict(f)
        if any(k.startswith("win_") for k in data):
            raise ValueError("Windowed slab needs its window emission refreshed too")
        n, axis = int(data["npix"]), int(data["axis"])
        box, z0, half = float(data["boxsize"]), float(data["z0"]), float(data["depth"]) / 2
        axx, axy = [k for k in range(3) if k != axis]
        edges = np.linspace(0, box, n + 1)
        esc, intrinsic = np.zeros((n, n)), np.zeros((n, n))
        count = 0
        with h5py.File(Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5") as f:
            positions = f["Group/GroupPos"][:]
        with h5py.File(CAT / f"ion_{snap:03d}_dtm.hdf5") as f:
            for group in (f, f.get("outside_only")):
                if group is None:
                    continue
                for start in range(0, len(group["gid"]), 1000000):
                    sl = slice(start, start + 1000000)
                    gids = group["gid"][sl]
                    good = (gids >= 0) & (gids < len(positions))
                    pos = positions[gids[good]]
                    keep = np.abs((pos[:, axis] - z0 + box / 2) % box - box / 2) < half
                    count += int(keep.sum())
                    escaped_rates, intrinsic_rates = photon_rates(group, sl)
                    for target, rates in ((esc, escaped_rates), (intrinsic, intrinsic_rates)):
                        values = rates[good][keep]
                        if not np.isfinite(values).all():
                            raise ValueError(f"Nonfinite slab emission: {snap}")
                        target += np.histogram2d(pos[keep, axx], pos[keep, axy], bins=(edges, edges), weights=values)[0]
        data.update(grid_nesc=esc, grid_nint=intrinsic, n_slab_halos=np.asarray(count))
        tmp = path.with_suffix(".refresh.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
        print(f"[slab] snap{snap:03d}: {count:,} halos; unchanged gas maps", flush=True)
    run("plot_showcase_slab_multiz.py", "--normalization-reference", "box", "--emissivity-mode", "relative", "--gas-scale", "linear", "--gas-palette", "BrBG_r", "--emissivity-palette", "YlOrRd", "--out-stem", "fig00_showcase_slab_multiz_box_normalized")


def bh_middle_summary(m, data):
    result = {}
    for snap in SNAPS:
        key = f"snap{snap:03d}_"
        lm = data[key + "logm"]
        fe = data[key + "fesc"]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = data[key + "mdot"] * m.MDOT_UNIT_MSUN_PER_YR / (m.EDD_COEFF_MSUN_PER_YR * data[key + "mbh"])
        base = (lm >= 10.5) & (lm < 11.5) & np.isfinite(lam) & (lam > 0)
        counts, medians = [], []
        for a, b in zip(m.LAMBDA_EDGES[:-1], m.LAMBDA_EDGES[1:]):
            selected = base & (lam >= a) & (lam < b)
            count = int(selected.sum())
            counts.append(count)
            medians.append(float(m.F_ESC_ISM * np.median(fe[selected])) if count >= m.MIN_PER_QUARTILE else None)
        result[str(snap)] = dict(counts=counts, medians=medians)
    return result


def execute(task):
    if task.startswith("source_") and task != "source_plot":
        return refresh_source(int(task.split("_")[1]))
    if task == "structure":
        run("plot_mstar_halo_number_density.py", "--force")
        m = module("plot_mstar_mhalo_relation")
        m.load_stats(force=True)
        run("plot_mstar_mhalo_relation.py")
    elif task == "emissivity":
        m = module("plot_global_emissivity_overview")
        m.build_cache(force=True)
        run("plot_global_emissivity_overview.py", "--force", "--overlay-thesan", "--thesan-mass-bins", "--halo-only")
        run("plot_outside_source_sensitivity.py")
        run("plot_outside_source_sensitivity_by_mass.py", "--force")
        r = module("plot_reionization_consistency")
        remove_generated(r.TABLE_CACHE)
        r.EMIS_CACHES = (m.THESAN_BINS_CACHE,)
        r.main()
    elif task == "absorption":
        run("plot_global_absorption_channels.py", "--force")
    elif task == "dust":
        m = module("plot_fig14_dust_comparison_summary")
        remove_generated(m.CACHE)
        m.main()
        run("plot_absorption_channels_by_mass.py", "--force")
    elif task == "sweep":
        run("plot_property_escape_sweep_grid.py", "--only", "mhalo", "--force")
    elif task == "concentration":
        m = module("plot_budget_concentration")
        m.plot(m.build_cache(force=True))
    elif task == "fig56":
        run("plot_fig5_fig6_catalog_style.py", "--force")
    elif task == "uv":
        run("plot_muv_xiion_observational_axis.py", "--force", "--snaps", *SNAPS)
        run("plot_muv_budget_truncation.py", "--mhalo", "--mhalo-source", "full", "--sync")
    elif task == "atlas":
        m = module("plot_property_density_atlas")
        m.base.load_stats(force=True)
        m.plot_mstar_atlas()
        for prop in m.PROPERTIES:
            m.build_stats(prop, force=True)
            m.plot_property_atlas(prop)
    elif task == "photon_density":
        m = module("plot_photon_density_fig5_style_allcatalog")
        path = m.base.CACHE_DIR / "photon_density_fig5_style_ndot_allcatalog_no086_v1_all15.npz"
        remove_generated(path)
        m.main()
    elif task == "fesc_distribution":
        m = module("plot_fig09c_fesc_distribution")
        remove_generated(m.CACHE)
        run("plot_fig09c_fesc_distribution.py")
    elif task == "bh":
        m = module("plot_bh_activity_fesc_split")
        with np.load(m.CACHE) as old:
            before = bh_middle_summary(m, old)
        data = m.build_cache(force=True)
        after = bh_middle_summary(m, data)
        write_json(REPORT / "bh_middle_curve_changes.json", dict(before=before, after=after, lambda_edges=m.LAMBDA_EDGES.tolist(), annotated_break_band=list(m.BREAK_BAND)))
        m.plot_mass_grid(data)
        m.plot_violin_mass_grid(data)
    elif task == "environment":
        m = module("plot_env_ratio_curves")
        m.env.VARIANT = "dustfree"
        for snap in SNAPS:
            m.env.compute_snapshot(snap=snap, radius_cmpc=10.0, grid_size=256, cat_chunk=1000000, fof_chunk=2000000, min_count=50, workers=4, force=True, grouping="quartiles")
        run("plot_env_ratio_curves.py")
    elif task == "spectra":
        run("plot_band_resolved_escape.py")
    elif task == "angular":
        run("plot_mu_profile_shape_multiredshift.py", "--force", "--sync", "--version", "current")
    elif task == "sightline":
        run("plot_sightline_bias_v2.py", "--rebuild")
    elif task == "showcase":
        refresh_slab()
    elif task == "source_plot":
        for snap in CHANGED:
            status = json.loads((REPORT / f"source_{snap:03d}.json").read_text())
            if status["status"] != "complete":
                raise ValueError(f"Source cache still incomplete: {snap}")
        run("plot_source_property_density.py")
    else:
        raise ValueError(task)


def publish(task, start):
    import fitz
    result = []
    for stem in FIGURES.get(task, []):
        candidates = [ROOT / "figures" / sub / (stem + ".pdf") for sub in ("modern_astrophysics_series", "multi_z")]
        if stem == "fig01c_global_absorption_channels":
            candidates = [ROOT / "figures/modern_astrophysics_series" / (module("plot_global_absorption_channels").figure_stem() + ".pdf")]
        elif stem == "fig22_env_ratio_curves":
            candidates = [module("plot_env_ratio_curves").OUT_DIR / "fig_env_ratio_curves_dustfree.pdf"]
        elif stem == "fig06c_property_escape_sweep_grid_mhalo_only":
            candidates = [ROOT / "figures/modern_astrophysics_series" / (stem + "_no126_136.pdf")]
        candidates = [p for p in candidates if p.exists() and p.stat().st_mtime >= start]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one freshly generated PDF for {stem}: {candidates}")
        source = candidates[0]
        with fitz.open(source) as doc:
            if len(doc) != 1:
                raise ValueError(f"Unexpected PDF page count for {stem}")
            page = doc[0]
            if not page.get_text().strip():
                raise ValueError(f"Missing PDF labels: {stem}")
            pix = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2))
            preview = REPORT / "previews" / (stem + ".png")
            preview.parent.mkdir(parents=True, exist_ok=True)
            pix.save(preview)
            if np.frombuffer(pix.samples, dtype=np.uint8).std() < 2:
                raise ValueError(f"Blank figure: {stem}")
            bounds = list(page.rect)
        dest = ROOT / "text/fig" / (stem + ".pdf")
        shutil.copy2(source, dest)
        png = source.with_suffix(".png")
        if png.exists() and png.stat().st_mtime >= start:
            shutil.copy2(png, dest.with_suffix(".png"))
        result.append(dict(**identity(dest), sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), bounds=bounds))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=(*TASKS, *(f"source_{s:03d}" for s in CHANGED), "source_plot"))
    ap.add_argument("--publish-only", action="store_true", help="Retry publication after a completed reduction failed PDF validation or filename lookup.")
    args = ap.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    record = dict(task=args.task, status="running", start=start, job=os.environ.get("SLURM_JOB_ID"), inputs=[identity(CAT / f"ion_{s:03d}_{v}.hdf5") for s in SNAPS for v in ("dtm", "dustfree")])
    path = REPORT / f"{args.task}.json"
    if args.publish_only:
        previous = json.loads(path.read_text())
        if not previous.get("reduction_complete") and "in publish\n" not in previous.get("error", ""):
            raise ValueError("Previous reduction did not finish; it must be rerun")
        record = previous
        record["previous_error"] = record.pop("error", None)
        record["status"] = "running"
        start = record["start"]
    write_json(path, record)
    try:
        if not args.publish_only:
            execute(args.task)
        record["reduction_complete"] = True
        for entry in record["inputs"]:
            if identity(entry["path"]) != entry:
                raise RuntimeError(f"Catalogue changed during reduction: {entry['path']}")
        record["figures"] = publish(args.task, start)
        record["status"] = "complete"
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record["end"] = time.time()
        write_json(path, record)


if __name__ == "__main__":
    main()
