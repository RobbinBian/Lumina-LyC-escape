# Current catalogs_newgc workflow / 当前 catalog 生成流程

Use this workflow for the current `catalogs_newgc` generation. The project owner has confirmed that the previously incomplete snapshot inputs are now complete. The old instruction excluding snap074, snap102, snap106, and snap111 from stellar-mass analysis is superseded.

当前分析使用完整 snapshot 和对应 group catalog 生成的 `catalogs_newgc`。snap074、snap102、snap106、snap111 不再因旧数据不完整或旧版 `M_stars == 0` 现象而默认排除。目录名为 `catalogs_newgc`（复数），与现有代码一致。

## Code used by the current workflow

| Stage | Existing source files | Role |
| --- | --- | --- |
| Official input routing | `code/pipeline/config.py`, `refresh_simtree.sh` | Select the official above/below-z=4.75 trees and maintain the flat snapshot/group-file view |
| Current halo selection | `code/pipeline/rebuild_runlists_newgc.py` | Build matching `runlist_snapNNN.npy`/TSV from the current group catalog |
| IC and photon preparation | `build_ics.py`, `compute_L.py`, `colt_thesan_xl.py`, `code/thesan_python/` | Extract per-halo COLT inputs and prepare luminosities |
| Streaming COLT and merge | `code/pipeline/pipeline_halo.py`, `pipeline_halo.slurm`, `merge_catalog.py` | Run dust/dustfree models, write partials, and merge by current GID |
| Outside-source correction | `code/pipeline/correct_outside_stars.py` | Add outside-star and outside-only-host fields against the same input version |
| Historical aperture reconciliation | `code/pipeline/restore_mstars_fof_aperture.py` | Restore previously overwritten FoF stellar masses; only applicable to those historical files |
| RT recovery | `prepare_rt_recovery.py`, `run_recovery_campaign_task.py`, `prepare_rt_recovery_retry.py`, `build_recovery_union.py` | Prepare and run identified missing-halo campaigns |
| Final recovered products | `prepare_recovered_catalog.py`, `merge_recovered_catalog.py`, `publish_complete_recovery.py` | Prepare corrected recovered rows and publish validated catalog unions |
| Publication checks | `audit_published_recovery.py`, `revalidate_published_recovery.py` | Audit published products against their campaign manifest |

Unqualified filenames in this table are under `code/pipeline/`. These production scripts were already included in the initial upload and have been checked against the working LyC sources. The obsolete part was the documentation and its primary entry point.

## Inputs and directories

`config.py` routes snapshots through `get_simpath(snap)`:

- `snap <= 121`: `LUMINA_Z_HIGH`, under `/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75`.
- `snap > 121`: `LUMINA_Z_LOW`, under `/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75`.
- `refresh_simtree.sh` links their `snapshots/` and `group_files/` contents into `simtree/above` and `simtree/below`.
- Current production runlists/done logs: `/home/yuanbian/project/LyC/tables_newgc`.
- Current analysis catalogs: `/orcd/pool/008/yuanbian/LyC/catalogs_newgc/ion_NNN_{dtm,dustfree}.hdf5`.

The generic `TABLES_DIR` and `CATALOGS_DIR` defaults still use `tables/` and `catalogs/`. Pass the explicit newgc overrides at execution, merge, and correction stages. GIDs, cached ICs, runlists, done logs, partials, and group properties must all belong to the same snapshot/group-catalog version.

A complete new rebuild needs fresh runlists and execution state. Reusing a done log from the incomplete-input campaign can skip work even after the underlying snapshot has been completed. Likewise, previously generated ICs must not be reused blindly. Configure fresh `ICS_DIR`, `OUTPUT_DIR`, and `CONFIG_DIR` before a new campaign, or use the Python driver's corresponding CLI overrides. Resume existing newgc work only when its input version is known to match.

## Generation sequence

These are compute-node/HPC instructions, not commands executed during the GitHub documentation update. Before using the existing Slurm wrapper on a clone, adapt its hard-coded `PIPELINE_DIR`, interpreter, partitions, log paths, and the paths in `config.py` to the intended checkout. Preserve the production catalogs by choosing separate output/state directories for a fresh reproduction.

### 1. Refresh the input view and rebuild runlists

After reviewing the configured paths, refresh the flat input view with `bash code/pipeline/refresh_simtree.sh`. Build the runlists on a suitably provisioned compute node:

```bash
LYC_ROOT="$HOME/project/LyC"
NEWGC_TABLES="$LYC_ROOT/tables_newgc"
NEWGC_CATALOGS="/orcd/pool/008/yuanbian/LyC/catalogs_newgc"
PY="$HOME/.conda/envs/astro/bin/python"
cd "$LYC_ROOT/code/pipeline"

"$PY" rebuild_runlists_newgc.py   --snaps 24,36,48,57,66,74,80,86,92,97,102,106,111,116,121   --outdir "$NEWGC_TABLES"
```

Selection is `GroupLenType[:,4] >= MIN_STARS` and `GroupLenType[:,0] >= MIN_GAS_CELLS`; the current settings are 1 and 4. This selects candidates for RT; the final internal-source catalog need not contain every selected group. Inspect every requested snapshot's output: this historical builder logs missing inputs/errors and continues, so an exit code alone does not prove all runlists were produced.

### 2. Run the streaming pipeline with matching newgc paths

The following example submits snap074 after its runlist has been generated; 102, 106, and 111 use the same workflow. Retain the same task partitioning when resuming a campaign.

```bash
sbatch --export="ALL,SNAP=74,DTM=both,TABLES_DIR=$NEWGC_TABLES,CATALOGS_DIR=$NEWGC_CATALOGS"   pipeline_halo.slurm
```

The wrapper forwards `TABLES_DIR` and `CATALOGS_DIR` to `pipeline_halo.py` and its chained submissions. It performs IC generation, luminosity calculation, COLT execution, and extraction. Review the array and resource settings before submitting. Historical launchers such as `resubmit_paused.sh` describe a specific earlier campaign and are not the default fresh-build command.

### 3. Merge after all partial writers have finished

Run this on a compute node after the entire snapshot campaign has finished, including chained retries:

```bash
"$PY" pipeline_halo.py --snap 74 --merge --dtm both   --tables-dir "$NEWGC_TABLES"   --catalogs-dir "$NEWGC_CATALOGS"
```

This produces `ion_074_dtm.hdf5` and `ion_074_dustfree.hdf5` beneath the selected catalog directory. The merge reloads group properties through `merge_catalog.get_halo_properties`; its `M_stars` comes from `GroupMassType[:,4]`.

### 4. Add outside-source fields

```bash
"$PY" correct_outside_stars.py --snap 74 --dtm both   --tables-dir "$NEWGC_TABLES"   --catalogs-dir "$NEWGC_CATALOGS"
```

The runlist override matters here as well, including for the outside-only population. See [catalog_format.md](catalog_format.md) for the distinction between legacy stored correction fields and the photon normalization used by current analysis.

### 5. Recover and validate any missing RT rows

The later recovery/publication scripts listed above are part of the provenance of the current products. Their historical Slurm wrappers reference September campaign manifests, completion reports, and storage directories. Those are runtime products, not bundled input data, and the wrappers must not be treated as a generic one-command rebuild.

For a new campaign, generate its own manifests and completion reports, then use `prepare_recovered_catalog.py`, `merge_recovered_catalog.py`, and the publication/audit tools on that campaign's inputs. Do not reuse prior GID lists against a changed group catalog. Reproducing published products includes the applicable recovery, correction, and validation steps in addition to the basic merge.

## Analysis use and stellar masses

The current analysis sequence in both `plot_mstar_ndot_redshift_sequence.py` and `plot_mstar_mhalo_relation.py` includes:

```text
024, 036, 048, 057, 066, 074, 080, 086, 092, 097, 102, 106, 111, 116, 121
```

- `M_stars` in the current catalog is the FoF stellar mass, in `1e10 Msun/h`.
- Stellar mass inside `R200` is a different aperture. Use an explicitly identified R200 field/calculation when that is the scientific quantity of interest; do not replace FoF mass for only four snapshots as a general repair.
- Do not exclude 074, 102, 106, or 111 by snapshot number because of the old incomplete-input diagnosis.
- For logarithmic stellar-mass axes or statistics that require positive masses, apply and report the appropriate per-row finite/positive-mass selection. This is not a blanket selection rule for halo-mass or photon-budget analyses.
- A zero entry alone does not establish whether an object is physically starless or an old-data artifact. Determine that from the current fields, aperture, provenance, and the research question.
- Regenerate input-dependent analysis caches when changing from the older incomplete catalogs to the current newgc products.

**中文说明：** 旧版关于这四个 snapshot 的整批排除建议已经撤销。现在应使用完整 snapshot 对应的 `catalogs_newgc` 生成代码和结果，并依据研究问题统一质量口径、逐行处理无效值。不能把旧数据不完整造成的现象当作这些 snapshot 永久不可用的理由。
