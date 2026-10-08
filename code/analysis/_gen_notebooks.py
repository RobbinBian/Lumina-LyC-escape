#!/usr/bin/env python3
"""Generate Jupyter notebooks from plotting scripts."""

import re
import nbformat
from pathlib import Path

ANALYSIS_DIR = Path("/home/yuanbian/project/LyC/code/analysis")
OUT_DIR = Path("/home/yuanbian/project/LyC/notebooks")
OUT_DIR.mkdir(exist_ok=True)

GROUPS = [
    {
        "name": "nb01_yeh_reference",
        "title": "Yeh+2023 Paper Figure Reproductions (Fig 4–14)",
        "desc": (
            "Direct Lumina reproductions of the key figures from "
            "Yeh et al. (2023) MNRAS 520, 2757.  "
            "All escaped photon quantities use f_esc^cloud = 0.18 × catalog f_esc."
        ),
        "scripts": [
            "plot_global_fesc_emissivity_fig4_style.py",
            "plot_photon_density_fig5_style.py",
            "plot_photon_density_fig5_dust_compare.py",
            "plot_photon_luminosity_fig7_style.py",
            "plot_photon_rate_vs_properties_fig8_style.py",
            "plot_fig9_style.py",
            "plot_effective_sfr_surface_density_catalog.py",
            "plot_fig10_fig11_style.py",
            "plot_fig12_style.py",
            "plot_fig13_style.py",
            "plot_fig14_style.py",
            "plot_yeh2023.py",
        ],
    },
    {
        "name": "nb02_geometry_anisotropy",
        "title": "Geometry & Angular Anisotropy Analysis",
        "desc": (
            "LyC escape anisotropy relative to the stellar angular-momentum axis, "
            "ISM/CGM geometry effects, escape-channel morphology, "
            "and rare bright-leaker angular diagnostics."
        ),
        "scripts": [
            "plot_anisotropy.py",
            "plot_mu_analysis.py",
            "plot_geometry_effects.py",
            "plot_geometry_deep_dive.py",
            "plot_geometry_mass_bins.py",
            "plot_escape_channel_decomposition.py",
            "plot_escape_channel_profiles.py",
            "plot_rare_leakers_anisotropy.py",
            "plot_gal3d_fesc.py",
        ],
    },
    {
        "name": "nb03_science_results",
        "title": "Science Results & Paper-Quality Figures",
        "desc": (
            "Discovery-level science figures: non-monotonic f_esc, photon-budget "
            "takeover, dust onset, literature-style driver planes, "
            "mass–redshift synthesis, and final paper-clean figures."
        ),
        "scripts": [
            "plot_discovery_summary.py",
            "plot_nonmonotonic_fesc.py",
            "plot_high_mass_diagnostics.py",
            "plot_preliminary_science_figures.py",
            "plot_priority_science_figures.py",
            "plot_paper_clean_figures.py",
            "plot_literature_style_fesc_drivers.py",
            "plot_integrated_mass_redshift_synthesis.py",
            "plot_shape_fesc.py",
        ],
    },
    {
        "name": "nb04_data_overview",
        "title": "Data Distribution & Multi-z Overview",
        "desc": (
            "Catalog demographics, photon-budget summary, "
            "and multi-redshift escape-fraction overview across all merged snapshots."
        ),
        "scripts": [
            "plot_data_distribution_overview.py",
            "plot_multi_z.py",
        ],
    },
]

# ── helpers ───────────────────────────────────────────────────────────────────

def extract_docstring(code: str) -> str:
    m = re.search(r'(?:#!/[^\n]*\n)?\s*"""(.*?)"""', code, re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


def split_script(code: str, script_path: Path) -> tuple[str, str, str]:
    """Return (imports_cell, defs_cell, exec_cell)."""

    # 1. normalise line endings
    code = code.replace("\r\n", "\n")

    # 2. strip shebang
    code = re.sub(r"^#!/[^\n]*\n", "", code)

    # 3. strip top-level module docstring
    code = re.sub(r'^\s*""".*?"""\s*\n?', "", code, count=1, flags=re.DOTALL)
    code = re.sub(r"^\s*'''.*?'''\s*\n?", "", code, count=1, flags=re.DOTALL)

    # 4. comment out Agg backend (any capitalisation)
    code = re.sub(
        r'^([ \t]*)(matplotlib\.use\(["\'][Aa]gg["\']\))',
        r"\1# \2  # replaced by %matplotlib inline",
        code,
        flags=re.MULTILINE,
    )

    # 5. replace __file__ with the actual absolute path string
    actual_path = str(script_path.resolve())
    code = code.replace("__file__", f'"{actual_path}"')

    # 6. inject plt.show() before every plt.close() call (inside function bodies too)
    code = re.sub(
        r"([ \t]*)(plt\.close\([^)]*\))",
        r"\1plt.show()  # inline display\n\1\2",
        code,
    )

    # 5. split: imports vs everything-else vs __main__
    lines = code.split("\n")
    import_lines, rest_lines, main_lines = [], [], []

    main_indent = None
    in_main = False

    for line in lines:
        stripped = line.strip()

        # detect __main__ guard
        if re.match(r'^if\s+__name__\s*==\s*["\']__main__["\']\s*:', stripped):
            in_main = True
            main_indent = len(line) - len(line.lstrip())
            continue

        if in_main:
            if line == "" or line.startswith(" " * (main_indent + 1)) or line.startswith("\t"):
                # inside __main__ block – de-indent one level
                main_lines.append(re.sub(r"^    ", "", line, count=1))
            else:
                # back to top-level
                in_main = False
                rest_lines.append(line)
            continue

        # imports go to imports cell
        if re.match(r"^(import |from )", stripped) or re.match(
            r"^#\s*matplotlib\.use", stripped
        ):
            import_lines.append(line)
        else:
            rest_lines.append(line)

    imports = "\n".join(import_lines).strip()
    defs = "\n".join(rest_lines).strip()
    exec_code = "\n".join(main_lines).strip()

    # (plt.show() already injected globally in step 6 above)

    # if no __main__ block: try to find a lone plot()/main() call at the very end
    if not exec_code:
        tail_match = re.search(
            r"\n((?:\w+\(\)\s*)+)$", defs, re.MULTILINE
        )
        if tail_match:
            exec_code = tail_match.group(1).strip()
            defs = defs[: tail_match.start()].strip()

    return imports, defs, exec_code


def script_title(filename: str) -> str:
    name = filename.replace("plot_", "").replace(".py", "")
    return name.replace("_", " ").title()


# ── notebook builder ──────────────────────────────────────────────────────────

def build_notebook(group: dict) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    cells = []

    # ── title ──
    cells.append(
        nbformat.v4.new_markdown_cell(
            f"# {group['title']}\n\n{group['desc']}\n\n"
            f"**Scripts included:** {', '.join(f'`{s}`' for s in group['scripts'])}"
        )
    )

    # ── global setup ──
    cells.append(
        nbformat.v4.new_code_cell(
            "%matplotlib inline\n"
            "import matplotlib\n"
            "matplotlib.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 150})\n"
            "print('Notebook ready.')"
        )
    )

    for script_name in group["scripts"]:
        path = ANALYSIS_DIR / script_name
        if not path.exists():
            print(f"  [skip] {script_name} not found")
            continue

        code = path.read_text()
        doc = extract_docstring(code)
        title = script_title(script_name)
        imports_cell, defs_cell, exec_cell = split_script(code, path)

        short_doc = doc[:400] + ("…" if len(doc) > 400 else "")

        # section header
        cells.append(
            nbformat.v4.new_markdown_cell(
                f"---\n## {title}\n\n"
                f"*Source: `code/analysis/{script_name}`*\n\n"
                f"{short_doc}"
            )
        )

        if imports_cell:
            cells.append(nbformat.v4.new_code_cell(imports_cell))

        if defs_cell:
            cells.append(nbformat.v4.new_code_cell(defs_cell))

        if exec_cell:
            cells.append(nbformat.v4.new_code_cell(exec_cell))
        else:
            cells.append(
                nbformat.v4.new_code_cell(
                    "# No __main__ block detected — call the plot/main function below:\n"
                    "# plot()  or  main()"
                )
            )

    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "astro",
        "language": "python",
        "name": "astro",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    return nb


# ── main ──────────────────────────────────────────────────────────────────────

for group in GROUPS:
    nb = build_notebook(group)
    out = OUT_DIR / f"{group['name']}.ipynb"
    with open(out, "w") as f:
        nbformat.write(nb, f)
    n_code = sum(1 for c in nb.cells if c["cell_type"] == "code")
    print(f"Created {out.name}  ({len(nb.cells)} cells, {n_code} code cells)")
