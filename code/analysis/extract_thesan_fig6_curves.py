#!/usr/bin/env python3
"""Extract vector curves from THESAN Fig. 6 in the arXiv source PDF."""

from __future__ import annotations

from pathlib import Path
import csv
import re
import tarfile
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "figures" / "_digitized" / "thesan_fig6"
WORK.mkdir(parents=True, exist_ok=True)
ARXIV_SRC = ROOT / "figures" / "_digitized" / "thesan_fig4" / "arxiv2205.02238.tar.gz"
FIG_PDF = WORK / "src" / "img" / "wp_combine_one_nohist.pdf"
OUT_NPZ = WORK / "thesan_fig6_digitized.npz"
OUT_CSV = WORK / "thesan_fig6_digitized.csv"

PDF_URL = "https://arxiv.org/e-print/2205.02238"

AXES = {
    "ndot": (66.8, 41.83125, 288.0, 216.0),
    "mstar": (66.8, 257.83125, 288.0, 216.0),
    "mhalo": (66.8, 473.83125, 288.0, 216.0),
}

XTICK_Z = np.arange(6.0, 13.0)
XTICK_X = np.asarray(
    [95.931876, 147.542351, 192.249378, 231.683770, 266.959036, 298.869396, 328.001272],
    dtype=np.float64,
)
X_COEF = np.polyfit(np.log1p(XTICK_Z), XTICK_X - 66.8, 1)


def ensure_pdf() -> None:
    if FIG_PDF.exists():
        return
    if not ARXIV_SRC.exists():
        raise FileNotFoundError(f"Missing {ARXIV_SRC}; download {PDF_URL} first.")
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARXIV_SRC, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.endswith("img/wp_combine_one_nohist.pdf")]
        if not members:
            raise RuntimeError("Could not find img/wp_combine_one_nohist.pdf in arXiv source.")
        member = members[0]
        member.name = "img/wp_combine_one_nohist.pdf"
        tar.extract(member, FIG_PDF.parent.parent)


def main_stream(pdf_path: Path) -> str:
    blob = pdf_path.read_bytes()
    for match in re.finditer(rb"stream\r?\n", blob):
        raw = blob[match.end() : blob.find(b"endstream", match.end())].strip(b"\r\n")
        try:
            decoded = zlib.decompress(raw).decode("latin1")
        except Exception:
            continue
        if "66.8 41.83125" in decoded and "66.8 473.83125" in decoded:
            return decoded
    raise RuntimeError("Could not locate main figure content stream.")


def path_points(path: str) -> tuple[np.ndarray, np.ndarray]:
    tokens = path.replace("\n", " ").split()
    xs: list[float] = []
    ys: list[float] = []
    i = 0
    while i < len(tokens) - 2:
        if tokens[i + 2] in {"m", "l"}:
            try:
                xs.append(float(tokens[i]))
                ys.append(float(tokens[i + 1]))
            except ValueError:
                pass
            i += 3
        else:
            i += 1
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def rgb_from_style(style: str) -> tuple[float, float, float] | None:
    matches = re.findall(r"([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+RG", style.replace("\n", " "))
    if not matches:
        return None
    return tuple(float(x) for x in matches[-1])


def dash_from_style(style: str) -> str:
    return "dash" if "[" in style and "] 0 d" in style else "solid"


def panel_name(x0: float, y0: float) -> str:
    for name, (xx, yy, _, _) in AXES.items():
        if abs(x0 - xx) < 1.0e-3 and abs(y0 - yy) < 1.0e-3:
            return name
    raise RuntimeError(f"Unknown panel x0={x0} y0={y0}")


def z_from_x(x: np.ndarray, x0: float) -> np.ndarray:
    log1pz = ((x - x0) - X_COEF[1]) / X_COEF[0]
    return np.exp(log1pz) - 1.0


def value_from_y(y: np.ndarray, panel: str) -> np.ndarray:
    if panel == "ndot":
        log_value = 52.0 + (y - 41.83125) / (98.006671 - 41.83125)
    elif panel == "mstar":
        log_value = 6.0 + (y - 275.462832) / (319.769967 - 275.462832)
    elif panel == "mhalo":
        log_value = 8.0 + (y - 473.83125) / 54.0
    else:
        raise ValueError(panel)
    return 10.0**log_value


def quantity_from_rgb(rgb: tuple[float, float, float] | None) -> str:
    if rgb is None:
        return "intrinsic"
    if tuple(round(v, 3) for v in rgb) == (0.0, 0.0, 1.0):
        return "escaped"
    return "unknown"


def extract() -> list[dict[str, object]]:
    ensure_pdf()
    text = main_stream(FIG_PDF)
    pattern = re.compile(
        r"q\s+([0-9.]+)\s+([0-9.]+)\s+288\s+216\s+re\s+W\s+n\s+(.*?)\n\n(.*?)\n\nS\nQ",
        re.S,
    )
    curves: list[dict[str, object]] = []
    for match in pattern.finditer(text):
        x0 = float(match.group(1))
        y0 = float(match.group(2))
        panel = panel_name(x0, y0)
        style = match.group(3)
        quantity = quantity_from_rgb(rgb_from_style(style))
        if quantity == "unknown":
            continue
        dash = dash_from_style(style)
        x, y = path_points(match.group(4))
        if x.size < 3:
            continue
        _, _, w, h = AXES[panel]
        inside = (x >= x0) & (x <= x0 + w) & (y >= y0) & (y <= y0 + h)
        if np.count_nonzero(inside) < 3:
            continue
        z = z_from_x(x[inside], x0)
        value = value_from_y(y[inside], panel)
        ok = np.isfinite(z) & np.isfinite(value) & (value > 0)
        order = np.argsort(z[ok])
        curves.append(
            {
                "panel": panel,
                "quantity": quantity,
                "kind": "median" if dash == "solid" else "percentile",
                "z": z[ok][order],
                "value": value[ok][order],
            }
        )

    # Split the two percentile curves into p16/p84 by their typical value.
    grouped: dict[tuple[str, str], list[int]] = {}
    for i, curve in enumerate(curves):
        if curve["kind"] == "percentile":
            grouped.setdefault((str(curve["panel"]), str(curve["quantity"])), []).append(i)
    for _, indices in grouped.items():
        indices = sorted(indices, key=lambda idx: float(np.nanmedian(curves[idx]["value"])))
        if len(indices) == 2:
            curves[indices[0]]["kind"] = "p16"
            curves[indices[1]]["kind"] = "p84"

    order = {"p16": 0, "median": 1, "p84": 2, "percentile": 3}
    curves.sort(key=lambda c: (str(c["panel"]), str(c["quantity"]), order.get(str(c["kind"]), 9)))
    return curves


def write_outputs(curves: list[dict[str, object]]) -> None:
    arrays: dict[str, object] = {
        "n_curves": np.asarray(len(curves), dtype=np.int32),
        "source_pdf": np.asarray(str(FIG_PDF)),
        "source_arxiv": np.asarray(PDF_URL),
    }
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["curve_id", "panel", "quantity", "kind", "z", "value"])
        for i, curve in enumerate(curves):
            z = np.asarray(curve["z"], dtype=np.float64)
            value = np.asarray(curve["value"], dtype=np.float64)
            arrays[f"curve_{i}_z"] = z
            arrays[f"curve_{i}_value"] = value
            arrays[f"curve_{i}_panel"] = np.asarray(str(curve["panel"]))
            arrays[f"curve_{i}_quantity"] = np.asarray(str(curve["quantity"]))
            arrays[f"curve_{i}_kind"] = np.asarray(str(curve["kind"]))
            for zz, vv in zip(z, value):
                writer.writerow([i, curve["panel"], curve["quantity"], curve["kind"], zz, vv])
    np.savez_compressed(OUT_NPZ, **arrays)
    print(f"[write] {OUT_NPZ}")
    print(f"[write] {OUT_CSV}")


def main() -> None:
    curves = extract()
    write_outputs(curves)


if __name__ == "__main__":
    main()
