#!/usr/bin/env python3
"""Require complete coverage before computing LOS validation conclusions."""

import argparse
import json
from pathlib import Path

import numpy as np

import validate_los_full as V


def load_results(work, snap, n, fingerprint):
    result = dict(done=np.zeros(n, bool), q=np.full((n, 5, 3), np.nan),
                  audit=np.full((n, len(V.AUDITS)), np.nan),
                  unfinished=np.full((n, 5), -1), status=np.full(n, "", dtype="U240"))
    seen = np.zeros(n, bool)
    for path in sorted((work / "parts").glob(f"snap{snap}_*.npz")):
        with np.load(path) as data:
            if str(data["fingerprint"]) != fingerprint:
                raise ValueError(f"Wrong manifest: {path}")
            ix = data["index"]
            if np.any(seen[ix]):
                raise ValueError(f"Overlapping result indices: {path}")
            seen[ix] = True
            for key in result:
                result[key][ix] = data[key]
    return result


def summaries(values):
    values = np.asarray(values)
    good = np.isfinite(values)
    if not good.any():
        return {"n": 0}
    return dict(n=int(good.sum()), p01_p16_p50_p84_p99=np.percentile(values[good], [1, 16, 50, 84, 99]).tolist(),
                fraction_abs_gt_0p1=float(np.mean(abs(values[good]) > .1)),
                fraction_abs_gt_0p3=float(np.mean(abs(values[good]) > .3)))


def mass_binned(meta, q, edges):
    output = []
    mass = np.log10(meta["m200"])
    for lo, hi in zip((10.5, 10.9, 11.2), (10.9, 11.2, 11.5)):
        in_mass = (mass >= lo) & (mass < hi)
        rows = []
        for left, right in zip(edges[:-1], edges[1:]):
            take = in_mass & (meta["lam"] >= left) & (meta["lam"] < right)
            if take.sum() >= 40:
                rows.append(dict(lambda_center=float(np.sqrt(left*right)), n=int(take.sum()),
                                 median_log_NH=np.median(np.log10(q[take, :, 0]), axis=0).tolist(),
                                 median_log_NHI=np.median(np.log10(q[take, :, 1]), axis=0).tolist(),
                                 median_log_fHI=np.median(np.log10(q[take, :, 1]/q[take, :, 0]), axis=0).tolist()))
        output.append(dict(log_mass=[lo, hi], bins=rows))
    return output


def coefficients(x, y, weights):
    sw = np.sqrt(weights)
    beta = np.linalg.lstsq(x*sw[:, None], y*sw, rcond=None)[0]
    return beta.tolist()


def report(work):
    manifest = json.loads((work / "manifest.json").read_text())
    data = {snap: load_results(work, snap, n, manifest["fingerprint"])
            for snap, n in manifest["targets"].items()}
    progress = {s: dict(completed=int(d["done"].sum()), total=len(d["done"]),
                        errors=int(np.char.startswith(d["status"], "ERROR").sum())) for s, d in data.items()}
    print(json.dumps(progress, indent=2), flush=True)
    if not all(d["done"].all() for d in data.values()):
        print("Incomplete: no population conclusions computed.")
        return False
    if any(p["errors"] for p in progress.values()):
        raise RuntimeError("Per-halo errors remain; investigate before publishing a report")
    for path, expected in manifest["sha256"].items():
        if V.sha256(path) != expected:
            raise RuntimeError(f"Input/code changed during validation: {path}")
    results = dict(progress=progress, variants=V.VARIANTS, audits={}, figure21r={}, figure21t={})
    text = ["# Full-Sample LOS Validation", "", "All manifest targets have been attempted. No paper caches or figures were replaced.", "",
            "## Definitions", "",
            "Production COLT loads FoF gas and cuts it at 2 R200; its template emission and escape radii are R200. Thus the earlier claim that production uses all spatial gas in this sphere was not supported by the active builder.", "",
            "This test holds the nearest-cell reconstruction, BPASS weights, EoS convention, and temperature estimator fixed. It is not a comparison with exact COLT photon trajectories, nor a causal test of AGN feedback.", "",
            "Method contrasts use shared source uniforms and per-star directions. Differences from the historical cache additionally include a new Monte Carlo realization.", "",
            "## Coverage", ""]
    meta = {}
    for snap, d in data.items():
        meta[snap] = dict(np.load(work / f"targets_{snap}.npz"))
        statuses, counts = np.unique(d["status"], return_counts=True)
        source_fraction = d["audit"][:, 0]
        source_fraction = source_fraction[np.isfinite(source_fraction)]
        audit = dict(status=dict(zip(statuses.tolist(), counts.tolist())),
                     unfinished_per_variant=np.maximum(d["unfinished"], 0).sum(axis=0).tolist(),
                     halos_with_unfinished=np.sum(d["unfinished"] > 0, axis=0).tolist(),
                     nonpositive_NHI=np.sum(d["q"][:, :, 1] <= 0, axis=0).tolist(),
                     outside_ndot_fraction=summaries(d["audit"][:, 0]),
                     n_with_source_weights=len(source_fraction),
                     fraction_with_outside_sources=float(np.mean(source_fraction > 0)),
                     fraction_outside_ndot_gt_1percent=float(np.mean(source_fraction > .01)),
                     fraction_outside_ndot_gt_10percent=float(np.mean(source_fraction > .1)))
        results["audits"][snap] = audit
        text.append(f"- Snapshot {snap}: {len(d['done']):,} targets; statuses {audit['status']}; halos with unfinished rays {audit['halos_with_unfinished']}.")
        text.append(f"- Snapshot {snap}: among {len(source_fraction):,} targets with valid source weights, the outside-source photon fraction exceeds 1% in {100*audit['fraction_outside_ndot_gt_1percent']:.2f}% and 10% in {100*audit['fraction_outside_ndot_gt_10percent']:.2f}%.")
        V.save_npz(work / f"merged_{snap}.npz", **d, fingerprint=manifest["fingerprint"])
    rmeta, rd = meta["121"], data["121"]
    selected = np.flatnonzero(rmeta["figrow"] >= 0)
    selected = selected[np.argsort(rmeta["figrow"][selected])]
    old = dict(np.load(work / "figure21r_original.npz"))
    old_q = np.column_stack([old["NH"], old["NHI"], old["Tcol"]])
    q = rd["q"][selected]
    good = (np.isfinite(old_q[:, :2]).all(axis=1) & (old_q[:, :2] > 0).all(axis=1) &
            np.isfinite(q[:, :, :2]).all(axis=(1, 2)) & (q[:, :, :2] > 0).all(axis=(1, 2)) &
            (rd["unfinished"][selected] == 0).all(axis=1))
    results["figure21r"]["original_n"] = len(selected)
    results["figure21r"]["common_valid_n"] = int(good.sum())
    differences = {}
    for j, name in enumerate(V.VARIANTS):
        if j == 0:
            ref = old_q[good]
            key = "resampling_vs_historical"
        else:
            ref = q[good, j-1]
            key = name + "_vs_previous"
        with np.errstate(divide="ignore", invalid="ignore"):
            differences[key] = {label: summaries(np.log10(q[good, j, col]/ref[:, col]))
                                for col, label in enumerate(("NH", "NHI", "T"))}
    differences["all_fixes_vs_repeat"] = {label: summaries(np.log10(q[good, 3, col]/q[good, 0, col]))
                                          for col, label in enumerate(("NH", "NHI", "T"))}
    results["figure21r"]["paired_differences_dex"] = differences
    merged_q = np.concatenate([old_q[good, None, :], q[good]], axis=1)
    bmeta = {k: rmeta[k][selected][good] for k in ("m200", "lam")}
    bins = mass_binned(bmeta, merged_q, old["lam_edges"])
    results["figure21r"]["curve_order"] = ["historical"] + list(V.VARIANTS)
    results["figure21r"]["mass_binned"] = bins
    text += ["", "## Figure 21r", "", f"Common positive, finite columns and completed rays: {good.sum():,}/{len(good):,} halos. All method contrasts below use these same halos.", "",
             "| Contrast | Median change in log NH | Median change in log NHI | 16th-84th range in log NHI |", "|---|---:|---:|---|"]
    for key, value in differences.items():
        nh, nhi = value["NH"]["p01_p16_p50_p84_p99"], value["NHI"]["p01_p16_p50_p84_p99"]
        text.append(f"| {key} | {nh[2]:+.4f} | {nhi[2]:+.4f} | {nhi[1]:+.4f}, {nhi[3]:+.4f} |")
    text += ["", "Trend comparisons use identical mass and lambda bins with at least 40 common halos:", ""]
    for band in bins:
        if not band["bins"]:
            continue
        first, last = band["bins"][0], band["bins"][-1]
        nh = np.subtract(last["median_log_NH"], first["median_log_NH"])
        nhi = np.subtract(last["median_log_NHI"], first["median_log_NHI"])
        text.append(f"- log mass {band['log_mass']}: endpoint change (NH, NHI) historical ({nh[0]:+.3f}, {nhi[0]:+.3f}) dex; corrected ({nh[4]:+.3f}, {nhi[4]:+.3f}) dex; half step ({nh[5]:+.3f}, {nhi[5]:+.3f}) dex.")
    pairs = dict(np.load(work / "pairs.npz"))
    n = manifest["paired_candidates"]
    pair_q = np.full((n, 2, 5, 3), np.nan)
    pair_unf = np.full((n, 2, 5), -1)
    for epoch, snap in enumerate(("116", "121")):
        take = meta[snap]["pair"] >= 0
        pair_q[meta[snap]["pair"][take], epoch] = data[snap]["q"][take]
        pair_unf[meta[snap]["pair"][take], epoch] = data[snap]["unfinished"][take]
    valid = (np.isfinite(pair_q[:, :, :, :2]).all(axis=(1, 2, 3)) &
             (pair_q[:, :, :, :2] > 0).all(axis=(1, 2, 3)) & (pair_unf == 0).all(axis=(1, 2)))
    old_available = np.zeros(n, bool)
    old_available[pairs["old_k"]] = True
    common = valid & old_available
    x = np.column_stack([np.ones(n), pairs["dlam"], np.diff(pairs["lsfr"], axis=1)[:, 0], np.diff(pairs["lm"], axis=1)[:, 0]])
    old_log = np.log10(np.maximum(np.stack([pairs["old_NH"], pairs["old_NHI"]], axis=-1), 1.e-30))
    old_delta = old_log[:, 1] - old_log[:, 0]
    old_delta = np.column_stack([old_delta, old_delta[:, 1] - old_delta[:, 0]])
    fits = {}
    original = {}
    for j, name in enumerate(("NH", "NHI", "fHI")):
        original[name] = coefficients(x[pairs["old_k"]], old_delta[:, j], pairs["old_w"])
    fits["historical_original_sample"] = original
    old_sel = common[pairs["old_k"]]
    fits["historical_common_sample"] = {name: coefficients(x[pairs["old_k"]][old_sel], old_delta[old_sel, j], pairs["old_w"][old_sel])
                                        for j, name in enumerate(("NH", "NHI", "fHI"))}
    for j, variant in enumerate(V.VARIANTS):
        delta = np.diff(np.log10(pair_q[common, :, j, :2]), axis=1)[:, 0]
        delta = np.column_stack([delta, delta[:, 1] - delta[:, 0]])
        fits[variant] = {name: coefficients(x[common], delta[:, col], np.ones(common.sum()))
                         for col, name in enumerate(("NH", "NHI", "fHI"))}
    curve_q = pair_q[common]
    curve_dlam = pairs["dlam"][common]
    continuous = []
    for left, right in zip(np.linspace(-.9, .9, 19)[:-1], np.linspace(-.9, .9, 19)[1:]):
        take = (curve_dlam >= left) & (curve_dlam < right)
        if take.sum() < 30:
            continue
        dlog = np.diff(np.log10(curve_q[take, :, :, :2]), axis=1)[:, 0]
        continuous.append(dict(dlog_lambda=float(np.median(curve_dlam[take])), n=int(take.sum()),
                               median_dlog_NH=np.median(dlog[:, :, 0], axis=0).tolist(),
                               median_dlog_NHI=np.median(dlog[:, :, 1], axis=0).tolist(),
                               median_dlog_fHI=np.median(dlog[:, :, 1]-dlog[:, :, 0], axis=0).tolist()))
    results["figure21t"] = dict(candidate_n=n, all_variants_valid_n=int(valid.sum()),
                                  common_historical_n=int(common.sum()), previously_missing_valid_n=int((valid & ~old_available).sum()),
                                  coefficient_order=["intercept", "dlog_lambda", "dlog_SFR", "dlog_Mhalo"], coefficients=fits,
                                  unadjusted_running_medians=continuous)
    text += ["", "## Figure 21t", "", f"{valid.sum():,}/{n:,} pairs have valid completed columns in all variants; {common.sum():,} also have historical results. Previously missing pairs now valid: {(valid & ~old_available).sum():,}.", "",
             "Coefficients of dlog lambda controlling for changes in SFR and halo mass:", "",
             "| Estimator | NH | NHI | NHI/NH |", "|---|---:|---:|---:|"]
    for name, fit in fits.items():
        text.append(f"| {name} | {fit['NH'][1]:+.5f} | {fit['NHI'][1]:+.5f} | {fit['fHI'][1]:+.5f} |")
    text += ["", "A stable coefficient sign or binned trend establishes robustness to the tested numerical choices only. Absolute agreement with COLT's transport solution and physical causality are not tested.", ""]
    (work / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (work / "report.md").write_text("\n".join(text))
    print("\n".join(text), flush=True)
    plot_comparison(work, bins)
    return True


def plot_comparison(work, bins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for col, band in enumerate(bins):
        x = [b["lambda_center"] for b in band["bins"]]
        for row, field in enumerate(("median_log_NH", "median_log_NHI")):
            for j, label, style in ((0, "Historical", "--"), (1, "Legacy repeat", ":"), (4, "Corrected", "-"), (5, "Half step", "-.")):
                axes[row, col].plot(x, [b[field][j] for b in band["bins"]], style, label=label)
            axes[row, col].set_xscale("log")
            axes[row, col].set_title(f"log Mhalo {band['log_mass'][0]}-{band['log_mass'][1]}", fontsize=10)
            if row:
                axes[row, col].set_xlabel("Eddington ratio")
        axes[0, 0].set_ylabel("Median log NH [cm^-2]")
        axes[1, 0].set_ylabel("Median log NHI [cm^-2]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(work / "figure21r_validation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=V.WORK)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    complete = report(args.work)
    if args.require_complete and not complete:
        raise SystemExit(2)
