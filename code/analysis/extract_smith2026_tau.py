#!/usr/bin/env python3
"""Extract the Lumina mass-weighted curve in Smith et al. (2026), Fig. 9."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "figures/_digitized/smith2026_tau"
PDF = WORK / "smith2026_2605.18939.pdf"
CACHE = WORK / "smith2026_fig9_mass_weighted.npz"
SOURCE_URL = "https://arxiv.org/pdf/2605.18939"
TABLE_TAU = 0.0544


def extract(pdf: Path = PDF) -> dict[str, np.ndarray]:
    import fitz

    with fitz.open(pdf) as document:
        page = document[10]
        if "Cumulative optical depth" not in page.get_text():
            raise ValueError("Expected Figure 9 on PDF page 11")
        paths = page.get_drawings()

    # Calibrate from actual major tick strokes, not text bounding boxes.
    left, bottom = 83.98240661621094, 260.4604797363281
    x_ticks, y_ticks = [], []
    for path in paths:
        box = path["rect"]
        if path["color"] != (0.0, 0.0, 0.0) or len(path["items"]) != 1:
            continue
        if (abs(box.y1 - bottom) < 1e-4 and box.width < 1e-4
                and 2 < box.height < 2.5 and left - 1e-4 <= box.x0 < 300):
            x_ticks.append(box.x0)
        if (abs(box.x0 - left) < 1e-4 and box.height < 1e-4
                and 2 < box.width < 2.5 and 120 < box.y0 <= bottom + 1e-4):
            y_ticks.append(box.y0)
    x_ticks = np.sort(x_ticks)
    y_ticks = np.sort(y_ticks)[::-1]
    if len(x_ticks) != 13 or len(y_ticks) != 7:
        raise ValueError("Unexpected Figure 9 tick calibration")
    z_ticks, tau_ticks = np.arange(3, 16), np.arange(7) * 0.01
    x_fit = np.polyfit(np.log(z_ticks), x_ticks, 1)
    y_fit = np.polyfit(y_ticks, tau_ticks, 1)
    if (np.max(np.abs(np.polyval(x_fit, np.log(z_ticks)) - x_ticks)) > 5e-5
            or np.max(np.abs(np.polyval(y_fit, y_ticks) - tau_ticks)) > 1e-7):
        raise ValueError("Axes are not consistent with log(z) and linear tau")

    candidates = [
        path for path in paths
        if path["color"] is not None
        and np.allclose(path["color"], [214/255, 39/255, 40/255])
        and path["dashes"].startswith("[ 4.")
        and len(path["items"]) > 50
        and path["rect"].x0 < 100 and path["rect"].x1 > 290
        and path["rect"].y0 > 120 and path["rect"].y1 < 260
    ]
    if len(candidates) != 1:
        raise ValueError("Could not uniquely identify the red mass-weighted dashed curve")
    items = candidates[0]["items"]
    points = [items[0][1]]
    for item in items:
        if item[0] != "l" or not np.allclose(item[1], points[-1], atol=1e-5):
            raise ValueError("Unexpected discontinuity or non-linear PDF segment")
        points.append(item[2])
    xy = np.asarray(points)
    z_raw = np.exp((xy[:, 0] - x_fit[1]) / x_fit[0])
    tau_raw = np.polyval(y_fit, xy[:, 1])
    if np.any(np.diff(z_raw) <= 0) or np.any(np.diff(tau_raw) < -1e-7):
        raise ValueError("Extracted cumulative curve is not monotonic")

    # The source axes display 3 <= z <= 15. Clip at their exact boundaries.
    z = np.r_[3.0, z_raw[(z_raw > 3) & (z_raw < 15)], 15.0]
    tau = np.interp(np.log(z), np.log(z_raw), tau_raw)
    if abs(tau[-1] - TABLE_TAU) > 5e-5 or not 0.015 < tau[0] < 0.016:
        raise ValueError("Curve endpoints are inconsistent with the published values")
    metadata = {
        "reference": "Smith et al. (2026), arXiv:2605.18939, Figure 9 lower panel",
        "url": SOURCE_URL,
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "pdf_page": 11,
        "quantity": "Global mass-weighted cumulative optical depth, red dashed curve",
        "method": "PDF vector-path extraction; log(z) and linear tau tick calibration",
        "x_fit": x_fit.tolist(),
        "y_fit": y_fit.tolist(),
        "z_range": [3.0, 15.0],
        "total_tau_table1": TABLE_TAU,
        "amplitude_rescaled": False,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, z=z, tau=tau, pdf_xy=xy, metadata=json.dumps(metadata))
    np.savetxt(CACHE.with_suffix(".csv"), np.column_stack([z, tau]), delimiter=",",
               header="redshift,tau_mass_weighted", comments="")
    CACHE.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Extracted {len(z)} vertices; tau(z=15)={tau[-1]:.8f}; Table 1 total={TABLE_TAU}")
    return {"z": z, "tau": tau}


def load_curve() -> dict[str, np.ndarray]:
    if not CACHE.exists():
        return extract()
    with np.load(CACHE, allow_pickle=False) as data:
        return {key: data[key] for key in ("z", "tau")}


if __name__ == "__main__":
    extract()
