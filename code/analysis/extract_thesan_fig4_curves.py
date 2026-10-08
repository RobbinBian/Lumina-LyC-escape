#!/usr/bin/env python3
"""Extract vector curves from the THESAN Fig. 4 PDF bundled with arXiv source."""

from __future__ import annotations

from pathlib import Path
import csv
import re
import tarfile
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "figures" / "_digitized" / "thesan_fig4"
WORK.mkdir(parents=True, exist_ok=True)
ARXIV_SRC = WORK / "arxiv2205.02238.tar.gz"
FIG_PDF = WORK / "src" / "img" / "global_all_no_dust_smooth.pdf"
OUT_NPZ = WORK / "thesan_fig4_digitized.npz"
OUT_CSV = WORK / "thesan_fig4_digitized.csv"

PDF_URL = "https://arxiv.org/e-print/2205.02238"

AXES = {
    "stellar_fesc": (53.8, 43.76875, 288.0, 252.0),
    "stellar_emissivity": (428.2, 43.76875, 288.0, 252.0),
    "halo_fesc": (53.8, 295.76875, 288.0, 252.0),
    "halo_emissivity": (428.2, 295.76875, 288.0, 252.0),
}

XTICK_Z = np.arange(6.0, 13.0)
XTICK_XREL = (
    np.array(
        [
            82.931876,
            134.542351,
            179.249378,
            218.683770,
            253.959036,
            285.869396,
            315.001272,
        ],
        dtype=np.float64,
    )
    - 53.8
)
X_COEF = np.polyfit(np.log1p(XTICK_Z), XTICK_XREL, 1)


def ensure_source_file() -> None:
    if FIG_PDF.exists():
        return
    if not ARXIV_SRC.exists():
        raise FileNotFoundError(
            f"Missing {ARXIV_SRC}. Download the arXiv source from {PDF_URL} first."
        )
    FIG_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARXIV_SRC, "r:gz") as tar:
        members = [
            m
            for m in tar.getmembers()
            if m.name.endswith("img/global_all_no_dust_smooth.pdf")
        ]
        if not members:
            raise RuntimeError("Could not find global_all_no_dust_smooth.pdf in arXiv source.")
        member = members[0]
        member.name = "img/global_all_no_dust_smooth.pdf"
        tar.extract(member, FIG_PDF.parent.parent)


def main_stream(pdf_path: Path) -> str:
    blob = pdf_path.read_bytes()
    for match in re.finditer(rb"stream\r?\n", blob):
        raw = blob[match.end() : blob.find(b"endstream", match.end())].strip(b"\r\n")
        try:
            decoded = zlib.decompress(raw).decode("latin1")
        except Exception:
            continue
        if "53.8 43.76875" in decoded and "428.2 43.76875" in decoded:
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
    raise RuntimeError(f"Unknown panel for clip box x0={x0} y0={y0}")


def z_from_x(x: np.ndarray, x0: float) -> np.ndarray:
    xrel = x - x0
    log1pz = (xrel - X_COEF[1]) / X_COEF[0]
    return np.exp(log1pz) - 1.0


def value_from_y(y: np.ndarray, y0: float, panel: str) -> np.ndarray:
    if panel.endswith("fesc"):
        return 0.37 * (y - y0) / 252.0
    log_value = 48.0 + (y - y0) / 57.29955375
    return 10.0**log_value


def curve_label(panel: str, rgb: tuple[float, float, float] | None, dash: str, width: float) -> tuple[str, str]:
    if panel.endswith("fesc"):
        if rgb is None and dash == "solid" and width > 2.0:
            return "global", "global"
        if rgb is None:
            return "exclude", "not_thesan"
        color_key = tuple(round(x, 3) for x in rgb)
        if color_key == (0.0, 0.0, 1.0):
            return "exclude", "comparison"
        if panel.startswith("halo"):
            mapping = {
                (0.122, 0.467, 0.706): (">1e11", "massbin"),
                (0.173, 0.627, 0.173): ("1e10_1e11", "massbin"),
                (1.0, 0.498, 0.055): ("1e9_1e10", "massbin"),
                (0.839, 0.153, 0.157): ("1e8_1e9", "massbin"),
                (0.58, 0.404, 0.741): ("<1e8", "massbin"),
            }
        else:
            mapping = {
                (0.122, 0.467, 0.706): (">1e9", "massbin"),
                (0.173, 0.627, 0.173): ("1e8_1e9", "massbin"),
                (1.0, 0.498, 0.055): ("1e7_1e8", "massbin"),
                (0.839, 0.153, 0.157): ("1e6_1e7", "massbin"),
                (0.58, 0.404, 0.741): ("<1e6", "massbin"),
            }
        return mapping.get(color_key, ("unknown", "unknown"))

    # Emissivity panels.
    quantity = "intrinsic" if dash == "dash" else "escaped"
    if rgb is None and width > 2.0:
        return "global", quantity
    color_key = tuple(round(x, 3) for x in rgb or ())
    if panel.startswith("halo"):
        mapping = {
            (0.122, 0.467, 0.706): ">1e11",
            (0.173, 0.627, 0.173): "1e10_1e11",
            (1.0, 0.498, 0.055): "1e9_1e10",
            (0.839, 0.153, 0.157): "1e8_1e9",
            (0.58, 0.404, 0.741): "<1e8",
        }
    else:
        mapping = {
            (0.122, 0.467, 0.706): ">1e9",
            (0.173, 0.627, 0.173): "1e8_1e9",
            (1.0, 0.498, 0.055): "1e7_1e8",
            (0.839, 0.153, 0.157): "1e6_1e7",
            (0.58, 0.404, 0.741): "<1e6",
        }
    return mapping.get(color_key, "unknown"), quantity


def extract() -> list[dict[str, object]]:
    ensure_source_file()
    text = main_stream(FIG_PDF)
    pattern = re.compile(
        r"q\s+([0-9.]+)\s+([0-9.]+)\s+288\s+252\s+re\s+W\s+n\s+(.*?)\n\n(.*?)\n\nS\nQ",
        re.S,
    )
    curves: list[dict[str, object]] = []
    for match in pattern.finditer(text):
        x0 = float(match.group(1))
        y0 = float(match.group(2))
        panel = panel_name(x0, y0)
        style = match.group(3)
        rgb = rgb_from_style(style)
        dash = dash_from_style(style)
        width_match = re.findall(r"([0-9.]+)\s+w", style)
        width = float(width_match[-1]) if width_match else 1.0
        label, quantity = curve_label(panel, rgb, dash, width)
        if label in {"exclude", "unknown"}:
            continue
        x, y = path_points(match.group(4))
        if x.size < 3:
            continue
        _, _, w, h = AXES[panel]
        inside = (x >= x0) & (x <= x0 + w) & (y >= y0) & (y <= y0 + h)
        if np.count_nonzero(inside) < 3:
            continue
        z = z_from_x(x[inside], x0)
        value = value_from_y(y[inside], y0, panel)
        ok = np.isfinite(z) & np.isfinite(value) & (value > 0.0)
        z = z[ok]
        value = value[ok]
        order = np.argsort(z)
        curves.append(
            {
                "panel": panel,
                "label": label,
                "quantity": quantity,
                "dash": dash,
                "rgb": rgb if rgb is not None else (0.0, 0.0, 0.0),
                "z": z[order],
                "value": value[order],
            }
        )
    return curves


def write_outputs(curves: list[dict[str, object]]) -> None:
    arrays: dict[str, object] = {
        "n_curves": np.asarray(len(curves), dtype=np.int32),
        "source_pdf": np.asarray(str(FIG_PDF)),
        "source_arxiv": np.asarray(PDF_URL),
    }
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["curve_id", "panel", "label", "quantity", "dash", "r", "g", "b", "z", "value"])
        for i, curve in enumerate(curves):
            prefix = f"curve_{i:02d}"
            arrays[f"{prefix}_panel"] = np.asarray(curve["panel"])
            arrays[f"{prefix}_label"] = np.asarray(curve["label"])
            arrays[f"{prefix}_quantity"] = np.asarray(curve["quantity"])
            arrays[f"{prefix}_dash"] = np.asarray(curve["dash"])
            arrays[f"{prefix}_rgb"] = np.asarray(curve["rgb"], dtype=np.float64)
            arrays[f"{prefix}_z"] = np.asarray(curve["z"], dtype=np.float64)
            arrays[f"{prefix}_value"] = np.asarray(curve["value"], dtype=np.float64)
            r, g, b = curve["rgb"]
            for z, value in zip(curve["z"], curve["value"]):
                writer.writerow([i, curve["panel"], curve["label"], curve["quantity"], curve["dash"], r, g, b, z, value])
    np.savez_compressed(OUT_NPZ, **arrays)
    print(f"[write] {OUT_NPZ}")
    print(f"[write] {OUT_CSV}")


def main() -> None:
    curves = extract()
    write_outputs(curves)
    for i, curve in enumerate(curves):
        z = np.asarray(curve["z"])
        value = np.asarray(curve["value"])
        print(
            f"{i:02d} {curve['panel']:18s} {curve['label']:12s} {curve['quantity']:10s} "
            f"N={z.size:3d} z=[{z.min():.2f},{z.max():.2f}] "
            f"value=[{np.nanmin(value):.3e},{np.nanmax(value):.3e}]"
        )


if __name__ == "__main__":
    main()
