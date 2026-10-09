# External data and path configuration

The code is archived with original paths intact. Adapt paths explicitly before running a clone. Use [newgc_workflow.md](newgc_workflow.md) for current complete-snapshot generation and analysis instructions.

Pass matching `tables_newgc` and `catalogs_newgc` overrides to generation, merge, and outside-source correction. The generic defaults in `config.py` still point to `tables/` and `catalogs/`; they do not select the newgc campaign automatically.

| Requirement | Original configuration/location |
| --- | --- |
| Official LUMINA outputs | `LUMINA_Z_HIGH` and `LUMINA_Z_LOW` in `code/pipeline/config.py` |
| Flat snapshot views | `SIMPATH_Z_HIGH`, `SIMPATH_Z_LOW`; see `refresh_simtree.sh` |
| Project directory | `CODE_BASE` |
| Large outputs | `POOL_BASE`, with derived `ICS_DIR`, `OUTPUT_DIR`, `CATALOGS_DIR` |
| COLT executable | `COLT_EXE`; production configuration uses `colt_nompi` |
| BPASS spectra | `BPASS_FILE`, originally `colt_tables/bpass-spectra-bin-imf_chab100.hdf5` |
| Dust model | `DUST_MODEL`, originally `colt_tables/MW_WeingartnerDraine.hdf5` |
| Recovered analysis catalogs | Some analysis scripts use `/orcd/pool/008/yuanbian/LyC/catalogs_newgc` and recovery directories directly |

Access to the simulation and spectral/dust tables must be obtained separately. No public download URL is asserted here. The snapshot reader handles the split-field data layout used by the project; copying a top-level HDF5 virtual dataset alone is not sufficient to supply all of its referenced data.

Runlists and done logs are generated products, not code. Generate them using the matching selection/pipeline scripts. The configuration under `run_configs_fig00b_proj/` and `run_configs_fig14_raytrace/` is a retained set of small historical examples; ordinary per-halo `run_configs/` output is omitted.

Reference tables under `data/reference/` and `figures/_digitized/` are retained because plots consume them. Their presence does not imply that all derived plot caches are included. Read their accompanying provenance and the consuming script for interpretation.

The existing pipeline README includes historical recovery/reset procedures. Choose commands for the intended snapshot and catalog vintage; it is not a single script to execute from top to bottom.
