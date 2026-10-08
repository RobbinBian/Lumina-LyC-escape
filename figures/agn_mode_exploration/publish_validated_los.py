#!/usr/bin/env python3
"""Publish corrected LOS measurements through the existing paper layouts."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

import validate_los_full as V

L, C = V.L, V.C
VARIANT = "gas_2r200"


def plot_columns():
    # The historical plotter closes its figure; retain it to check shared-spine labels.
    with patch.object(L.plt, "close"):
        L.plot_paper()
        fig = L.plt.gcf()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    upper, lower = fig.axes
    upper_boxes = [label.get_window_extent(renderer) for minor in (False, True)
                   for label in upper.yaxis.get_ticklabels(minor=minor) if label.get_visible()]
    upper_boxes = [box for box in upper_boxes if box.y1 >= upper.bbox.y0 and box.y0 <= upper.bbox.y1]
    for minor in (False, True):
        for label in lower.yaxis.get_ticklabels(minor=minor):
            if label.get_visible() and any(label.get_window_extent(renderer).overlaps(box) for box in upper_boxes):
                label.set_visible(False)
    out = L.HERE / "fig21r_los_columns"
    for ext in ("pdf", "png"):
        path = out.with_suffix("." + ext)
        fig.savefig(path, bbox_inches="tight", pad_inches=.025)
        shutil.copy2(path, V.ROOT / "text/fig" / path.name)
    L.plt.close(fig)


def cache_arrays(metas, merged, pairs, old_r, manifest):
    variant = manifest["variants"].index(VARIANT)
    for snap in (116, 121):
        d = merged[snap]
        if not d["done"].all() or np.any(d["unfinished"][:, variant] != 0):
            raise ValueError(f"Incomplete corrected measurements at snapshot {snap}")
        if str(d["fingerprint"]) != manifest["fingerprint"]:
            raise ValueError(f"Wrong validation fingerprint at snapshot {snap}")
    meta = metas[121]
    selected = np.flatnonzero(meta["figrow"] >= 0)
    selected = selected[np.argsort(meta["figrow"][selected])]
    np.testing.assert_array_equal(meta["figrow"][selected], np.arange(manifest["original_21r"]))
    np.testing.assert_array_equal(meta["lam"][selected], old_r["lam"])
    q = merged[121]["q"][selected, variant]
    r = dict(z=meta["z"], lam=meta["lam"][selected], NH=q[:, 0], NHI=q[:, 1], Tcol=q[:, 2],
             m200=meta["m200"][selected], lbol=meta["lbol"][selected], gids=meta["gids"][selected],
             lam_edges=old_r["lam_edges"])
    n = manifest["paired_candidates"]
    columns = np.full((n, 2, 3), np.nan)
    lam = np.full((n, 2), np.nan)
    gids = np.zeros((n, 2), dtype=np.int64)
    for epoch, snap in enumerate((116, 121)):
        m = metas[snap]
        use = m["pair"] >= 0
        ids = m["pair"][use]
        np.testing.assert_array_equal(np.sort(ids), np.arange(n))
        columns[ids, epoch] = merged[snap]["q"][use, variant]
        lam[ids, epoch] = m["lam"][use]
        gids[ids, epoch] = m["gids"][use]
    for values in (q[:, :2], columns[:, :, :2]):
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("The published column sample must be finite and positive")
    np.testing.assert_allclose(np.diff(np.log10(lam), axis=1)[:, 0], pairs["dlam"], rtol=1.e-12, atol=1.e-12)
    t = dict(k=np.arange(n), w=np.ones(n), NH=columns[:, :, 0], NHI=columns[:, :, 1],
             T=columns[:, :, 2], dlam=pairs["dlam"], lam0=lam[:, 0], lam1=lam[:, 1],
             lm=pairs["lm"], lsfr=pairs["lsfr"], gids=gids,
             z_gas=np.array([metas[s]["z"] for s in (116, 121)]), gas_snaps=np.array([116, 121]))
    return r, t


def statistics(r, t):
    endpoints = []
    mass = np.log10(r["m200"])
    for lo, hi, _ in L.PAPER_BANDS:
        band = dict(log_mass=[lo, hi])
        for name in ("NH", "NHI", "Tcol"):
            bins = []
            for left, right in zip(L.LAM_EDGES[:-1], L.LAM_EDGES[1:]):
                take = (mass >= lo) & (mass < hi) & (r["lam"] >= left) & (r["lam"] < right)
                values = r[name][take]
                values = values[np.isfinite(values)]
                if len(values) >= L.MIN_PER_BIN:
                    bins.append(dict(edges=[float(left), float(right)], n=len(values), median=float(np.median(values))))
            band[name] = dict(first=bins[0], last=bins[-1], delta_log10=float(np.log10(bins[-1]["median"]/bins[0]["median"])))
        endpoints.append(band)
    x = np.column_stack([np.ones(len(t["dlam"])), t["dlam"], np.diff(t["lsfr"], axis=1)[:, 0], np.diff(t["lm"], axis=1)[:, 0]])
    nh = np.diff(np.log10(t["NH"]), axis=1)[:, 0]
    nhi = np.diff(np.log10(t["NHI"]), axis=1)[:, 0]
    temp = np.diff(np.log10(t["T"]), axis=1)[:, 0]
    fits = {}
    rng = np.random.default_rng(0)
    for name, values in (("NH", nh), ("fHI", nhi-nh), ("NHI", nhi), ("T", temp)):
        good = np.isfinite(values)
        xx, yy = x[good], values[good]
        beta = np.linalg.lstsq(xx, yy, rcond=None)[0]
        bootstrap = []
        for _ in range(400):
            draw = rng.integers(0, len(yy), len(yy))
            bootstrap.append(np.linalg.lstsq(xx[draw], yy[draw], rcond=None)[0][1])
        lower, upper = np.percentile(bootstrap, [16, 84])
        fits[name] = dict(n=int(good.sum()), coefficients=beta.tolist(), lower=float(lower), upper=float(upper),
                          minus=float(beta[1]-lower), plus=float(upper-beta[1]))
        print(f"{name}: n={good.sum()}, beta={beta[1]:.6f}, -{beta[1]-lower:.6f}/+{upper-beta[1]:.6f}", flush=True)
    return dict(variant=VARIANT, count21r=len(r["lam"]), count21t=len(t["dlam"]),
                temperature_count21r=int(np.isfinite(r["Tcol"]).sum()), endpoints=endpoints,
                bootstrap_resamples=400, bootstrap_seed=0, bootstrap_percentiles=[16, 84], fits=fits)


def publish(work, plot_only=False):
    manifest = json.loads((work / "manifest.json").read_text())
    for path, expected in manifest["sha256"].items():
        if V.sha256(path) != expected:
            raise RuntimeError(f"Validation input changed: {path}")
    output = work / "published"
    output.mkdir(exist_ok=True)
    metas = {s: dict(np.load(work / f"targets_{s}.npz")) for s in (116, 121)}
    merged = {s: dict(np.load(work / f"merged_{s}.npz")) for s in (116, 121)}
    r, t = cache_arrays(metas, merged, dict(np.load(work / "pairs.npz")),
                        dict(np.load(work / "figure21r_original.npz")), manifest)
    V.save_npz(output / "los_columns_vs_lambda_snap121.npz", **r, validation_fingerprint=manifest["fingerprint"], variant=VARIANT)
    V.save_npz(output / "los_response_continuous.npz", **t, validation_fingerprint=manifest["fingerprint"], variant=VARIANT)
    if not plot_only:
        stats = statistics(r, t)
        stats["validation_fingerprint"] = manifest["fingerprint"]
        stats["source_sha256"] = {str(work / f"merged_{s}.npz"): V.sha256(work / f"merged_{s}.npz") for s in (116, 121)}
        (output / "paper_statistics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    # Route the unmodified historical plotting functions to the corrected caches.
    old_l, old_c = L.DATA, C.DATA
    try:
        L.DATA = C.DATA = output
        plot_columns()
        log = io.StringIO()
        with contextlib.redirect_stdout(log), L.plt.rc_context({"savefig.bbox": "tight", "savefig.pad_inches": .025}):
            C.report_and_plot()
        (output / "plot_report.txt").write_text(log.getvalue())
        print(log.getvalue(), flush=True)
    finally:
        L.DATA, C.DATA = old_l, old_c
    for path, expected in manifest["sha256"].items():
        if V.sha256(path) != expected:
            raise RuntimeError(f"Historical input overwritten: {path}")
    print(f"Published all three LOS figures; statistics: {output / 'paper_statistics.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=V.WORK)
    parser.add_argument("--plot-only", action="store_true", help="redraw without recomputing paper_statistics.json")
    args = parser.parse_args()
    publish(args.work, args.plot_only)
