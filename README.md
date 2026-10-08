# LUMINA LyC escape

Analysis and plotting scripts, HPC workflows, catalog construction, and COLT initial-condition preparation for the LUMINA Lyman-continuum escape-fraction project.

This repository archives the working research code as exported on 2026-10-08. Scientific scripts retain their original contents and project-relative paths. Notebook outputs are cleared in this copy. The original working directory and Git history are separate from this clean code repository.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/pipeline/` | Halo selection, IC preparation, COLT runs, catalog merging, recovery, validation, and Slurm jobs |
| `code/analysis/` | Scientific analysis, plot generation, and figure-refresh workflows |
| `code/thesan_python/` | Existing snapshot and group-catalog reading/conversion helpers |
| `figures/` | Additional exploratory analysis and plotting scripts, alongside small digitized reference tables |
| `notebooks/` | Analysis notebooks and catalog aggregation job |
| `config-ion-eq-RHD-template.yaml` | Shared COLT configuration template |
| `run_configs_fig00b_proj/`, `run_configs_fig14_raytrace/` | Archived configuration examples from specific figure runs |
| `data/reference/` | Small scientific reference inputs and their provenance |
| `legacy/` | Related older extraction and HPC scripts originally outside the LyC tree |
| `docs/catalog_format.md` | Existing catalog field documentation |
| `docs/source_manifest.tsv` | Original paths, SHA-256 checksums, exported sizes, and transformations |

Main workflow:

```text
LUMINA snapshots and group catalogs
  -> select_halos.py / runlists
  -> build_ics.py / COLT input preparation
  -> compute_L.py / run_colt.py (or pipeline_halo.py)
  -> catalog merging and validation
  -> analysis, notebooks, and figure scripts
```

Here, IC means the per-halo initial/input files prepared for COLT post-processing. This repository does not contain the initial conditions used to start the cosmological simulation.

## Environment and external inputs

The Python package versions available in the working `astro` environment are recorded in [docs/environment_snapshot.json](docs/environment_snapshot.json). Install core packages with:

```bash
python -m pip install -r requirements.txt
# Additional figure, notebook, and test tools, as needed:
python -m pip install -r requirements-optional.txt
```

These are observed dependencies, not a tested portable environment lock. Some specialized scripts also need separately installed software such as `gal3d`. The COLT executable, LUMINA snapshots/group catalogs, BPASS spectra, and dust tables are external requirements; see [docs/data_and_paths.md](docs/data_and_paths.md).

## Configure paths before running

The archived code contains the original MIT/ORCD paths and Slurm account/partition settings. A new clone does not automatically redirect those paths to itself.

1. Review `code/pipeline/config.py`: simulation paths, `CODE_BASE`, `POOL_BASE`, `COLT_EXE`, `BPASS_FILE`, and `DUST_MODEL`.
2. Review `code/pipeline/refresh_simtree.sh` before constructing the flat simulation view expected by the pipeline.
3. Review the selected Slurm script's working directory, Python executable, memory, array size, account, and partition.
4. Review analysis scripts for their catalog/cache paths. Some scripts specifically target recovered catalogs and September 2026 production campaigns.

Do not launch an archived job unchanged against an existing production directory. Several recovery and publication utilities intentionally rewrite catalog products.

## Workflow entry points

The detailed commands and historical operation notes are in [code/pipeline/README.md](code/pipeline/README.md), and the shell aliases are documented in [code/LYC_COMMANDS.md](code/LYC_COMMANDS.md).

| Stage | Files |
| --- | --- |
| Select halos | `code/pipeline/select_halos.py`, `select_halos.slurm` |
| Prepare COLT inputs | `code/pipeline/build_ics.py`, `colt_thesan_xl.py`, `build_ics.slurm` |
| Luminosity and radiative transfer | `compute_L.py`, `run_colt.py` and their Slurm scripts |
| Streaming per-halo workflow | `pipeline_halo.py`, `pipeline_halo.slurm`, `submit_pipeline.sh` |
| Merge and export catalogs | `merge_catalog.py`, `merge_stars.py`, `make_public_catalog.py` |
| Recovery and validation | `prepare_rt_recovery.py`, `merge_recovered_catalog.py`, `audit_published_recovery.py` and related scripts |
| Analysis and plotting | `code/analysis/`, `figures/agn_mode_exploration/`, `notebooks/` |
| Campaign-specific figure refresh | `code/analysis/refresh_post_recovery_figures.py` |

The repository preserves exploratory and historical scripts, including backup versions, rather than asserting that every script is a current production entry point.

## Data and validation

Large catalogs, ICs, snapshots, spectral/dust tables, caches, logs, generated figures, and manuscript files are not bundled. Small scientific reference inputs needed by plots are retained with their existing provenance.

[docs/export_validation.json](docs/export_validation.json) records archive-integrity and static syntax checks. Packaging does not rerun scientific calculations or establish numerical reproducibility on a new machine.

For future changes, review the selected file paths before committing. This clean repository is separate from the working `LyC` directory: editing a file in `LyC` does not automatically update its exported copy here.
