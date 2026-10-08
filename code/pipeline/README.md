# LyC Escape Fraction Pipeline

Computes Lyman Continuum (LyC) photon escape fractions (f_esc) for high-redshift galaxies in the THESAN-XL (Lumina) simulation.
Each halo is processed individually using the COLT Monte Carlo radiative transfer code, and results are merged into a snapshot-level catalog.

计算 THESAN-XL 模拟中高红移星系的 Lyman Continuum (LyC) 光子逃逸分数 (f_esc)。
使用 COLT Monte Carlo 辐射转移代码对每个 halo 逐一计算，最终合并成快照级别的 catalog。

---

## Pipeline Modes / Pipeline 模式

### Streaming Pipeline (Recommended / 推荐)

`pipeline_halo.py` chains all steps for each halo sequentially — intermediate files are deleted immediately after processing to minimize disk usage.

`pipeline_halo.py` 将每个 halo 的全部步骤串联执行，处理完立即删除中间文件，最小化磁盘占用：

```
select_halos → runlist_snapXXX.tsv
    ↓
pipeline_halo.py --dtm both (SLURM array, each task processes multiple halos):
    per halo:  build IC → compute L → run COLT (DTM=auto) → run COLT (DTM=0) → extract ×2 → delete IC
    → partial catalog HDF5 ×2 (one for dtm, one for dustfree)
    ↓
pipeline_halo.py --merge --dtm both
    → catalogs/ion_XXX_dtm.hdf5
    → catalogs/ion_XXX_dustfree.hdf5
    ↓ (optional)
make_public_catalog.py
    → catalogs/public_release_ion_XXX.hdf5 (scalar fields only, lightweight)
```

**Submission / 提交：**
```bash
# 1. Select halos (submit as SLURM job for large snapshots, needs 24-48 GB RAM)
#    筛选 halo（大 snap 需要 24-48 GB 内存，提交为 SLURM job）
#    For standard path (auto-detected): / 标准路径（自动选择）：
python select_halos.py --snap 121
#    For new subfind snapshots (066/080/097/116): / 新 subfind 快照：
python select_halos.py --snap 66 --simpath /orcd/data/mvogelsb/001/Lumina/500cMpc_new_subfind

# 2. Submit streaming pipeline (recommended: dust + dustfree in one job)
#    提交 streaming pipeline（推荐：一次跑 dust + dustfree）
sbatch --export=ALL,SNAP=121,DTM=both --time=12:00:00 --partition=ou_mki,mit_normal pipeline_halo.slurm

# 3. Merge partial catalogs after all tasks complete / 全部完成后 merge partial catalogs
#    (submit as SLURM job, not on login node! / 提交为 SLURM job，不要在登录节点跑！)
sbatch --job-name=merge121 --partition=ou_mki,mit_normal --time=02:00:00 --mem=64G --cpus-per-task=4 \
  --wrap "$HOME/.conda/envs/astro/bin/python -u pipeline_halo.py --snap 121 --merge --dtm both"

# 4. (Optional) Generate lightweight public release catalog
#    （可选）生成公开发布版轻量 catalog
python make_public_catalog.py --snap 121
```

**Options / 选项：**
```bash
# Run dust-only or dustfree-only / 只跑有尘埃或只跑无尘埃
sbatch --export=ALL,SNAP=121,DTM=auto --time=12:00:00 --partition=ou_mki,mit_normal pipeline_halo.slurm
sbatch --export=ALL,SNAP=121,DTM=0 --time=12:00:00 --partition=ou_mki,mit_normal pipeline_halo.slurm

# Only process halos with existing IC files (when disk is full)
# 只处理已有 IC 文件的 halo（磁盘满时）
sbatch --export=ALL,SNAP=121,DTM=both,EXISTING_ONLY=1 --time=12:00:00 pipeline_halo.slurm

# Smaller array to fit MaxSubmitJobLimit (200 tasks instead of 446)
# 缩小 array 以适应 MaxSubmitJobLimit（200 个 task 而非 446）
sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_TOTAL=446,SKIP_PHASE2=1 \
  --time=12:00:00 --partition=ou_mki,mit_normal --array=0-199 pipeline_halo.slurm

# Cleanup task: single task processes ALL remaining halos (reads done logs, skips completed)
# 清扫任务：单个 task 处理所有剩余 halo（读取 done log，跳过已完成的）
sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_TOTAL=1 \
  --time=24:00:00 --partition=ou_mki --array=0 pipeline_halo.slurm

# Resubmit individual failed tasks (keeps block-cyclic assignment stable)
# 重新提交个别失败的 task（保持 block-cyclic 分配稳定）
sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_OVERRIDE=4460 --array=10,42 pipeline_halo.slurm
```

---

## Resuming and Re-running / 断点续跑与重新运行

### Resume after preemption/timeout / 断点续跑（preempt/timeout 后）

The pipeline uses done logs: **only halos with `ok` status are considered complete**. `skip` and `fail` halos are retried in the next run. Existing IC files are reused automatically (skip build if present). Simply resubmit:

Pipeline 有 done log 机制，**只有 `ok` 状态的 halo 被视为已完成**，`skip` 和 `fail` 的 halo 会被重新处理。
正常模式下会自动复用已有的 IC 文件（存在则跳过 build，不存在则新建）。
直接重新提交即可：

```bash
sbatch --export=ALL,SNAP=121 pipeline_halo.slurm
```

### Full restart (clear all state) / 完全重新运行（清除所有状态）

If you need to start from scratch (e.g. after changing code or config), clear the following:

如果需要从头开始（例如修改了代码或配置），需要清除以下内容：

```bash
SNAP=121

# 1. Cancel running jobs / 取消正在运行的 job
scancel -u $USER   # or / 或 scancel <job_id>

# 2. Delete done logs (otherwise pipeline skips already-processed halos)
#    删除 done log（否则 pipeline 会跳过已处理的 halo）
#    DTM=both → done_logs_pipeline_both/
#    DTM=auto → done_logs_pipeline_dtm/,  DTM=0 → done_logs_pipeline_dustfree/
rm -f ~/project/LyC/tables/done_logs_pipeline_both/done_snap${SNAP}_*.tsv
rm -f ~/project/LyC/tables/done_logs_pipeline_dtm/done_snap${SNAP}_*.tsv
rm -f ~/project/LyC/tables/done_logs_pipeline_dustfree/done_snap${SNAP}_*.tsv

# 3. Delete partial catalogs (unmerged intermediate files)
#    删除 partial catalogs（未 merge 的中间文件）
rm -rf ~/orcd/pool/LyC/catalogs/partial_snap${SNAP}*/

# 4. Delete leftover IC files / 删除残留的 IC 文件（在 snap 子目录下）
rm -f ~/orcd/pool/LyC/ics/snap$(printf '%03d' $SNAP)/colt_$(printf '%03d' $SNAP)_g*.hdf5

# 5. Delete leftover COLT output (normally cleaned up automatically)
#    删除残留的 COLT output（正常情况下已被清理）
rm -rf ~/orcd/pool/LyC/output/tmp_g*/

# 6. Delete temporary COLT config files / 删除临时 COLT config 文件
rm -f ~/project/LyC/run_configs/config_$(printf '%03d' $SNAP)_g*.yaml

# 7. Resubmit / 重新提交
sbatch --export=ALL,SNAP=121,DTM=both pipeline_halo.slurm
```

**Note:** `runlist_snapXXX.tsv` does not need to be deleted unless you want to re-select halos.

**注意：** `runlist_snapXXX.tsv` 不需要删除，除非你要重新筛选 halo。

### Re-run specific halos / 只重跑部分 halo

To retry specific halos, delete their done log entries:

如果只想重跑特定 halo，删除它们的 done log 条目即可：
```bash
# Done logs are in tables/done_logs_pipeline_dtm/ or done_logs_pipeline_dustfree/,
# one file per task. Format: gid\tstatus (ok/skip/fail)
# Delete the relevant lines or the entire task's done log file.
#
# done log 在 tables/done_logs_pipeline_dtm/ 或 done_logs_pipeline_dustfree/ 下，每个 task 一个文件
# 格式：gid\tstatus (ok/skip/fail)
# 删除对应行或删除整个 task 的 done log 文件
```

---

## COLT Configuration / COLT 配置

Key settings in `config-ion-eq-RHD-template.yaml` / `config-ion-eq-RHD-template.yaml` 关键设置：

| Parameter / 参数 | Value / 值 | Description / 说明 |
|------|-----|------|
| `spherical_escape` | true | Spherical escape (not camera) / 球面逃逸（非 camera） |
| `escape_radius_bbox` | 0.5 | Escape radius = R_200 / 逃逸半径 = R_200 |
| `emission_radius_bbox` | 0.5 | Emission radius = R_200 / 发射半径 = R_200 |
| `n_side_map` | 10 | HEALPix resolution (12×10²=1200 pixels) / HEALPix 分辨率 |
| `n_mu` | 100 | Number of angular distribution bins / 角度分布 bin 数 |
| `output_radial_avg` | true | Radial surface brightness profile / 径向面亮度分布 |
| `output_stars` | true | Per-star escape data / 输出逐星逃逸数据 |
| `poly_cameras` | off | Cameras disabled / 不使用 camera（需要时可单独重跑） |
| `mu_north` | [Lx, Ly, Lz] | Aligned with halo angular momentum / 按 halo 角动量方向对齐 |

---

## Storage Thresholds / 存储阈值

To save disk space, large data products are only stored for halos meeting a threshold:

为节省磁盘空间，部分大型数据只对满足条件的 halo 存储：

| Data / 数据 | Threshold / 阈值 | Index / 索引 | Description / 说明 |
|------|------|------|------|
| 31-bin + radial_avg | pipeline-time Mstar ≥ 10^9.5 M☉ (≈3.16e9) | `massive_gid` | Energy-binned escape fractions / 按能量分 bin 的逃逸分数 |
| mu, mu2, map | Same / 同上 | `massive_gid` | Angular/HEALPix distributions / 角度/HEALPix 分布 |
| stars/ | All halos with stars inside emission sphere / 所有在 emission sphere 内有星的 halo | `stars/gid` | Variable-length per-star data / 变长，逐星数据 |

Halos below the threshold still have scalar data (f_esc, etc.), just no spatially resolved information.

不满足阈值的 halo 仍有标量数据（f_esc 等），只是没有空间分辨信息。

---

## Output Format / 输出格式

### File Naming / 文件命名

| File / 文件 | Description / 说明 |
|------|------|
| `catalogs/ion_121_dtm.hdf5` | With dust (DTM=auto), full data / 有尘埃（DTM=auto），完整数据 |
| `catalogs/ion_121_dustfree.hdf5` | Dust-free (DTM=0), full data / 无尘埃（DTM=0），完整数据 |
| `catalogs/public_release_ion_121.hdf5` | Lightweight public release, scalars only; dustfree fields have `_df` suffix / 轻量公开版，仅标量，dustfree 字段加 `_df` 后缀 |

### HDF5 Structure (`ion_121_dtm.hdf5` / `ion_121_dustfree.hdf5`)

```
ion_121_dtm.hdf5
│
├── attrs:                           # Cosmological parameters (from simulation header)
│   BoxSize, HubbleParam, Omega0, Redshift, Time,   # 宇宙学参数（从模拟 header 读取）
│   UnitLength_in_cm, UnitMass_in_g, UnitVelocity_in_cm_per_s
│
│── # ===== All halos (N entries, sorted by gid ascending; gid[i] ↔ field[i]) =====
│   # 所有 halo（N 个，按 gid 升序排列，gid[i] 对应各字段第 i 行）
│
├── gid                   (N,)  int64    FoF group ID
├── subhalo_id            (N,)  int64    Central subhalo ID (-1 if none) / 中心 subhalo ID（-1 表示无）
│
├── # Halo physical properties (FoF-derived; see M_stars provenance note below)
│   # Halo 物理属性（FoF-derived；M_stars 定义见下方说明）
├── M_200                 (N,)  float64  [1e10 Msun/h]  Virial mass / 维里质量
├── R_200                 (N,)  float64  [ckpc/h]       Virial radius / 维里半径
├── M_stars               (N,)  float64  [1e10 Msun/h]  Stellar mass / 恒星质量
├── M_stars_groupcat_original (N,) float64 [1e10 Msun/h]  Optional; original GroupMassType[:,4] for corrected snaps
├── M_gas                 (N,)  float64  [1e10 Msun/h]  Gas mass / 气体质量
├── SFR_200               (N,)  float64  [Msun/yr]      Star formation rate / 恒星形成率
│
├── # COLT RT results (scalars, all halos) / COLT 辐射转移结果（标量，所有 halo）
├── f_esc                 (N,)  float64  Total LyC escape fraction / 总 LyC 逃逸分数
├── f_esc_HI              (N,)  float64  HI-band escape fraction (13.6–24.6 eV) / HI 波段逃逸分数
├── f_esc_HeI             (N,)  float64  HeI-band escape fraction (24.6–54.4 eV) / HeI 波段逃逸分数
├── f_esc_HeII            (N,)  float64  HeII-band escape fraction (>54.4 eV) / HeII 波段逃逸分数
├── f_abs                 (N,)  float64  Dust absorption fraction / 尘埃吸收分数
├── f_HI / f_HeI / f_HeII (N,)  float64  Per-ion absorption fractions / 各离子吸收分数
├── f_src                 (N,)  float64  Effective source fraction / 有效辐射源分数
├── L_int                 (N,)  float64  [erg/s]        Intrinsic luminosity / 本征光度
├── Ndot_int              (N,)  float64  [photons/s]    Intrinsic photon rate / 本征光子率
├── l_abs                 (N,)  float64  [cm]           Mean absorption length / 平均吸收距离
├── n_radial_avg_pixels   (N,)  int32    Radial avg pixels (0 for non-massive) / 径向平均像素数
│
├── # Angular momentum (from Step 2b plateau algorithm) / 角动量（来自 Step 2b 的 plateau 算法）
├── L_hat                 (N, 3)  float64  Unit angular momentum vector [Lx, Ly, Lz] / 角动量单位向量
├── L_flag                (N,)   string   Alignment reliability / 对齐可靠性：
│                                         "stable_plateau" / "fallback_*"
│
├── # Energy bin edges (shared across snapshot, stored once) / 能量 bin 边界（全 snapshot 共享）
├── bin_edges_eV          (32,)  float64  [eV]  Boundaries for 31 bins (32 values) / 31 个 bin 的边界
│
│── # ===== Massive halos only (M entries; pipeline-time massive selection, separate gid index) =====
│   # massive halo 专属（M 个，独立 gid 索引）
│   # Note: use np.searchsorted(massive_gid, target_gid) to find position j
│   # 注意：需先在 massive_gid 中查找目标 halo 的位置 j，再用 field[j] 取值
│
├── massive_gid           (M,)     int64    GIDs with 31-bin data / 有 31-bin 数据的 halo GID
├── bin_L                 (M, 31)  float64  [erg/s]    Per-bin intrinsic luminosity / per-bin 本征光度
├── bin_Ndot              (M, 31)  float64  [photons/s] Per-bin intrinsic photon rate / per-bin 本征光子率
├── bin_f_esc             (M, 31)  float64  Per-bin escape fraction / per-bin 逃逸分数
├── bin_l_abs             (M, 31)  float64  [cm]       Per-bin mean absorption length / per-bin 平均吸收距离
├── radial_avg            (M, 100) float64  Angle-averaged radial profile (0–1.5×R_200) / 角度平均径向面亮度
├── bin_f_abs             (M, 31)  float64  Per-bin dust absorption fraction / per-bin 尘埃吸收分数
├── bin_f_src             (M, 31)  float64  Per-bin effective source fraction / per-bin 有效辐射源分数
├── mu                    (M, 100) float64  Angular distribution (cos θ along L_hat) / 角度分布
├── mu2                   (M, 100) float64  Angular distribution squared (for variance) / 角度分布平方
├── map                   (M, 1200) float64  HEALPix escape fraction map (n_side=10) / HEALPix 逃逸分数图
│
│── # ===== Dust model (shared across snapshot, stored once) / 尘埃模型（全 snapshot 共享） =====
│
├── dust/
│   ├── kappa             (31,)  float64  [cm^2/g]   Per-bin dust extinction cross section / per-bin 尘埃消光截面
│   ├── albedo            (31,)  float64             Per-bin single-scatter albedo / per-bin 单次散射反照率
│   ├── cosine            (31,)  float64             Per-bin Henyey-Greenstein g / per-bin Henyey-Greenstein g
│   └── attrs:
│       dust_to_metal     float  Dust-to-metal ratio (0 = dust-free, formula when auto) / 尘埃金属比
│       f_dust            float  Dust mass fraction / 尘埃质量分数
│       f_ion             float  Ionized gas dust correction / 电离气体尘埃修正
│       helium_fraction   float
│       hydrogen_fraction float
│       T_sputter         float  [K] Dust sputtering temperature threshold / 尘埃溅射温度阈值
│
│── # ===== Per-star data (S halos; only halos with stars inside emission sphere) =====
│   # 逐星数据（S 个 halo，仅含 emission sphere 内有星的 halo）
│   # n_star = number of valid stars inside emission sphere (r < R_200) for that halo
│   # n_star = 该 halo 在 emission sphere（r < R_200）内的有效星数
│
└── stars/
    ├── gid               (S,)    int64    GIDs with per-star data / 有逐星数据的 halo GID
    ├── offset            (S+1,)  int64    Flat-array offsets for each halo / 每个 halo 在 flat array 中的起止位置
    ├── Ndot_int          (P,)    float64  [photons/s]  Per-star intrinsic photon rate / per-star 本征光子率
    ├── Ndot_esc          (P,)    float64  [photons/s]  Per-star escaped photon rate / per-star 逃逸光子率
    ├── Ndot_src          (P,)    float64  [photons/s]  Per-star source photon rate / per-star 源光子率
    ├── particle_ids      (P,)    uint64   ParticleID (from IC, valid_mask filtered) / ParticleID（来自 IC）
    ├── age_star          (P,)    float64  [Gyr]  Stellar age / 恒星年龄
    └── m_init_star       (P,)    float64  [Msun] Initial stellar mass / 初始恒星质量
```

### `M_stars` Provenance / `M_stars` 来源与修正记录

`M_stars` is the current stellar mass in units of `1e10 Msun/h`. For most catalogs it is copied from the FoF group catalog field `GroupMassType[:,4]`. For snapshots 074, 102, 106, and 111, the merged catalogs were updated after a consistency check showed that the raw FoF `GroupMassType[:,4]` definition was not the cleanest quantity for stellar-mass binning.

`M_stars` 是当前恒星质量，单位为 `1e10 Msun/h`。大多数 catalog 中它直接来自 FoF group catalog 的 `GroupMassType[:,4]`。对 snap074、102、106、111，我们在一致性检查后做了 post-merge 更新，因为原始 FoF `GroupMassType[:,4]` 不是最适合做 stellar-mass binning 的干净定义。

The corrected definition is:

修正后的定义是：

- Sum `PartType4/Masses` for particles with `GFM_StellarFormationTime > 0`.
- Select particles within periodic distance `r <= Group_R_Crit200` from `GroupPos`.
- Keep the catalog unit `1e10 Msun/h`.
- Preserve the original FoF value as `M_stars_groupcat_original`.

Important interpretation:

重要解释：

- This is not a snap86-like merge misalignment. The affected catalogs had valid row alignment.
- `GroupLenType[:,4] > 0` does not necessarily mean formed stars are present; PartType4 also contains wind/non-stellar entries with `GFM_StellarFormationTime <= 0`.
- In all corrected snapshots, rows with original `M_stars == 0` did not become positive under the strict formed-star definition (`0 -> positive = 0`). Some originally positive rows became zero because the original value included material that is not a formed star inside `R200`.
- Mstar-based figures/bins should use the corrected `M_stars`. If needed, compare against `M_stars_groupcat_original` for provenance checks.

Correction command:

修正命令：

```bash
python code/pipeline/recompute_mstars_parttype4.py --snaps 74 102 106 111 --group-chunk 5000
```

Use a smaller `--group-chunk` for lower-redshift snapshots if memory is tight. The 2026-06-24 run used smaller chunks after an initial OOM with the old 200k default; verified peak RSS was about 10.4 GB for snap102, 9.3 GB for snap106, and 8.4 GB for snap111.

如果内存紧张，可以继续降低 `--group-chunk`。2026-06-24 这次修正是在旧的 200k chunk 触发 OOM 后改用小 chunk 完成的；验证到的峰值内存约为 snap102 10.4 GB、snap106 9.3 GB、snap111 8.4 GB。

Verification summary after correction:

修正后的验证摘要：

| Snap | Variant | Rows | Zero original | Zero corrected | Changed | Sum original -> corrected |
|------|---------|------|---------------|----------------|---------|----------------------------|
| 074 | dtm/dustfree | 13,368,438 | 6,975,556 | 7,289,279 | 1,408,250 | 7.718485e3 -> 6.661208e3 |
| 102 | dtm | 18,375,452 | 5,110,587 | 5,615,211 | 2,941,092 | 3.519655e4 -> 3.164362e4 |
| 102 | dustfree | 18,372,624 | 5,107,865 | 5,612,411 | 2,941,014 | 3.519652e4 -> 3.164361e4 |
| 106 | dtm/dustfree | 19,823,420 | 6,174,178 | 6,598,289 | 3,029,429 | 4.293369e4 -> 3.881278e4 |
| 111 | dtm/dustfree | 28,663,018 | 13,532,388 | 14,143,647 | 3,426,520 | 5.309298e4 -> 4.818183e4 |

All corrected `M_stars` arrays were verified to have no negative values and no NaNs. The catalog attrs include `M_stars_recomputed_from_parttype4=True` and `M_stars_groupcat_original_dataset="M_stars_groupcat_original"` for corrected files.

Analysis-use note: snap074, snap102, snap106, and snap111 should be excluded from stellar-mass-dependent diagnostic figures unless the zero-stellar-mass population is explicitly part of the analysis. Both the original FoF-provenance values and the stricter PartType4-in-`R200` values contain many `M_stars == 0` rows. This is not a row-alignment or merge-corruption problem, but mixing these snapshots into `M_stars` percentile or `M_stars`-binned figures can create misleading jumps. Current paper figures that depend on `M_stars` therefore use the clean merged set `024, 036, 048, 057, 080, 092, 097, 116, 121`.

所有修正后的 `M_stars` 都已验证无负值、无 NaN。修正文件的 attrs 包含 `M_stars_recomputed_from_parttype4=True` 和 `M_stars_groupcat_original_dataset="M_stars_groupcat_original"`。

分析使用说明：除非研究问题本身就是这些 `M_stars == 0` halo，否则 snap074、snap102、snap106、snap111 不应进入依赖恒星质量的诊断图。它们的原始 FoF 来源值和更严格的 `R200` 内 PartType4 formed-star 质量都会留下大量 `M_stars == 0` 行。这不是行错位或 merge 损坏，但把这些 snapshot 混进 `M_stars` 分位数图或按 `M_stars` 分 bin 的图，会产生误导性的跳变。因此当前文章里依赖 `M_stars` 的图默认使用干净 merged 集合：`024, 036, 048, 057, 080, 092, 097, 116, 121`。

**Indexing / 索引方式：**

- **Main index** (`gid`): All N halos sorted by gid ascending. `gid[i]` corresponds to `f_esc[i]`, `M_200[i]`, `L_hat[i]`, etc.
  **主索引** (`gid`)：所有 N 个 halo 按 gid 升序排列。`gid[i]` 对应 `f_esc[i]`、`M_200[i]`、`L_hat[i]` 等。
- **massive_gid index**: 31-bin/map/mu data for M pipeline-time massive halos. Use `massive_gid` as the authoritative availability list.
  **massive_gid 索引**：M 个 pipeline-time massive halo 的 31-bin/map/mu 数据。是否有详细数据以 `massive_gid` 为准。
- **stars/gid index**: Per-star data use flat arrays plus `stars/offset`; for halo position `i`, use `stars/field[offset[i]:offset[i+1]]`.
  `stars/gid` is unique but is not guaranteed to be sorted for all snapshots, so do not unconditionally use `np.searchsorted`.
  **stars/gid 索引**：逐星数据使用 flat array + `stars/offset`；对第 `i` 个 halo，用 `stars/field[offset[i]:offset[i+1]]` 读取。
  `stars/gid` 唯一，但不保证所有 snapshot 都已排序，因此不要无条件使用 `np.searchsorted`。

```python
# Reading example / 读取示例
import h5py, numpy as np

with h5py.File("ion_121_dtm.hdf5", "r") as f:
    gid = f["gid"][:]
    f_esc = f["f_esc"][:]

    # 31-bin data for a specific halo / 找某个 halo 的 31-bin 数据
    j = np.searchsorted(f["massive_gid"][:], target_gid)
    bin_f_esc = f["bin_f_esc"][j]        # (31,)

    # Per-star data for a specific halo / 找某个 halo 的逐星数据
    stars_gid = f["stars/gid"][:]
    if np.all(stars_gid[:-1] <= stars_gid[1:]):
        i = np.searchsorted(stars_gid, target_gid)
        assert i < len(stars_gid) and stars_gid[i] == target_gid
    else:
        i = {int(g): j for j, g in enumerate(stars_gid)}[int(target_gid)]
    s0, s1 = f["stars/offset"][i], f["stars/offset"][i + 1]
    Ndot_esc = f["stars/Ndot_esc"][s0:s1]   # (n_star,)
    pids     = f["stars/particle_ids"][s0:s1]

# Public release (scalars only, dust + dustfree combined)
# 公开版（仅标量，dust + dustfree 合并）
with h5py.File("public_release_ion_121.hdf5", "r") as f:
    gid    = f["gid"][:]
    f_esc  = f["f_esc"][:]       # with dust / 有尘埃
    f_esc_df = f["f_esc_df"][:]  # dust-free / 无尘埃
```

### Energy Bins / 能量 bin

COLT automatically divides photons into 31 energy bins (boundaries stored in `bin_edges_eV`, 32 values). The first three physical bands:

COLT 按能量自动划分 31 个 bin（边界存在 `bin_edges_eV`，32 个值）。前 3 个 bin 对应物理波段：

| Bin index / bin 索引 | Energy range / 能量范围 | Physical meaning / 物理意义 |
|----------|----------|---------|
| 0 | 13.6 – ~16.6 eV | Near HI ionization threshold / HI 电离阈附近 |
| ... | ... | ... |
| (HI band) | 13.6 – 24.59 eV | Ionize H / 电离 H |
| (HeI band) | 24.59 – 54.42 eV | Ionize He I / 电离 He I |
| (HeII band) | > 54.42 eV | Ionize He II / 电离 He II |

---

## Scheduling: Batch Chaining + Work Stealing / 调度：批次链式提交 + 工作窃取

Two mechanisms maximize node utilization within the SLURM MaxSubmitJobs=500 limit:

两个机制在 SLURM MaxSubmitJobs=500 限制下最大化节点利用率：

### Halo Assignment: Block-Cyclic / Halo 分配：块循环

Halos are assigned using block-cyclic distribution (BLOCK_SIZE=1000): each task gets contiguous blocks of 1000 GIDs, cycled across all effective tasks. This improves I/O locality since particles are sorted by FoF group in the snapshot files.

Halo 使用块循环分配（BLOCK_SIZE=1000）：每个 task 获得连续的 1000 GID 块，在所有 effective task 间循环。由于 snapshot 中粒子按 FoF 组排序，连续 GID 读取更高效。

### Batch Chaining / 批次链式提交

- The array is `0-445` (446 tasks per batch). `TASK_ID_OFFSET` shifts effective task IDs.
  每批 446 个 task，`TASK_ID_OFFSET` 偏移有效 task ID。
- Default `NUM_TASKS_TOTAL=4460` (10 batches × 446), so each task handles ~8.4k halos.
  默认 `NUM_TASKS_TOTAL=4460`（10 批 × 446），每个 task 处理 ~8.4k halo。
- After each batch finishes, array task 0 chains the next batch (offset += 446).
  每批结束后，array task 0 链式提交下一批（offset += 446）。
- After all 10 batches, if halos remain (preemption/failures), a new round starts from offset 0.
  10 批全部完成后，若有剩余 halo（抢占/失败），从 offset 0 开始新一轮。

**MaxSubmitJobs workaround / MaxSubmitJobs 规避方案：** When the 500-job limit is tight, submit smaller arrays (`--array=0-199` or `--array=0-49`) with `NUM_TASKS_TOTAL=446`. This covers fewer blocks per batch but stays within the limit. Use `NUM_TASKS_TOTAL=1 --array=0` as a cleanup task to mop up remaining halos after parallel batches finish.

当 500 job 限制紧张时，提交更小的 array（`--array=0-199` 或 `--array=0-49`），保持 `NUM_TASKS_TOTAL=446`。覆盖的块更少但不超限。用 `NUM_TASKS_TOTAL=1 --array=0` 作为清扫任务，在并行批次完成后处理剩余 halo。

### Work Stealing / 工作窃取

After finishing its round-robin halos (Phase 1, ~8h), each task enters Phase 2:
re-reads ALL done logs, finds globally unprocessed halos, and steals a disjoint partition.
This fills the remaining ~16h of the 24h time limit instead of sitting idle.

Phase 1（~8h）完成后，每个 task 进入 Phase 2：重新读取所有 done log，
找到全局未处理的 halo，窃取一个不重叠的分区继续处理，利用剩余 ~16h，不浪费。

- Steal halos are partitioned deterministically by `task_id % batch_size` → no overlap between tasks in the same batch.
  窃取的 halo 按 `task_id % batch_size` 确定性分区 → 同一批次内 task 不重叠。
- Done logs prevent duplicate processing across batches.
  done log 防止跨批次重复处理。
- Especially effective on preemptable queues: surviving tasks steal preempted tasks' remaining work.
  在 preemptable 队列上尤其有效：存活的 task 窃取被抢占 task 的剩余工作。

```bash
# Manually cap rounds or total tasks / 手动控制轮数或总 task 数
sbatch --export=ALL,SNAP=121,DTM=both,MAX_ROUNDS=5 pipeline_halo.slurm
sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_TOTAL=8920 pipeline_halo.slurm  # 20 batches
```

For preempted/timed-out tasks, simply resubmit — done logs prevent duplicate processing:

被抢占/超时的 task 直接重新提交即可，done log 保证不重复处理：
```bash
sbatch --export=ALL,SNAP=121,DTM=both pipeline_halo.slurm
```

---

## Configuration / 配置文件

Key parameters in `pipeline/config.py` / `pipeline/config.py` 关键参数：

```python
# Simulation data paths (auto-selected by get_simpath(snap))
# 模拟数据路径（由 get_simpath(snap) 自动选择）
SIMPATH_Z_HIGH       # snap 0-121 (z≥5): Flagship_new/output
SIMPATH_Z_LOW        # snap 122+ (z<5): Flagship_below_z_4p75_new/output
SIMPATH_NEW_SUBFIND  # snap 066,080,097,116: 500cMpc_new_subfind (updated group catalogs)

get_simpath(snap)    # Returns correct path based on snapshot number / 根据 snap 编号返回正确路径

ICS_DIR       # IC file directory (pool, temporary) / IC 文件目录（pool，临时）
OUTPUT_DIR    # COLT output directory (temporary, auto-cleaned in streaming mode) / COLT output 目录（临时）
CATALOGS_DIR  # Final catalog directory (pool, ~230 GB/snap) / 最终 catalog 目录
TABLES_DIR    # Runlist directory / runlist 目录
COLT_EXE      # COLT executable path / COLT 可执行文件路径
COLT_TEMPLATE # COLT config template path / COLT config 模板路径
RMAX_FACTOR   # IC extraction radius = RMAX_FACTOR × R_200 (default 2.0) / IC 提取半径
N_SIDE_MAP    # HEALPix resolution (default 10) / HEALPix 分辨率
```

**Simulation paths / 模拟路径：**

| Snapshot range / 快照范围 | Path / 路径 | Notes / 备注 |
|------|------|------|
| 0–121 (z ≥ 5) | `Flagship_new/output` | Original particle + group data / 原始粒子+群组数据 |
| 122+ (z < 5) | `Flagship_below_z_4p75_new/output` | Lower redshift extension / 低红移扩展 |
| 066, 080, 097, 116 | `500cMpc_new_subfind` | Updated subfind catalogs (different halo definitions, need separate runlists) / 更新后的 subfind catalog（不同 halo 定义，需要单独的 runlist） |

**Important / 重要：** Snapshots 066/080/097/116 use a different group catalog with updated halo definitions. Their runlists are **NOT compatible** with the original path — must regenerate with `select_halos.py --simpath=<new_subfind_path>`.

snap 066/080/097/116 使用了不同的群组 catalog（更新后的 halo 定义），其 runlist 与原路径**不兼容**，必须用 `select_halos.py --simpath=<新路径>` 重新生成。

---

## Directory Structure / 目录结构

```
pipeline/
├── config.py                  # Global configuration / 全局配置
├── pipeline_halo.py           # Streaming pipeline (recommended), supports --dtm both / 支持 --dtm both
├── pipeline_halo.slurm        # Streaming SLURM script / Streaming SLURM 脚本
├── make_public_catalog.py     # Generate lightweight public release catalog (post-merge) / 生成公开发布轻量 catalog
├── submit_pipeline.sh         # Batch pipeline SLURM chain submission / Batch pipeline SLURM 链式提交
├── select_halos.py            # Select halos / 筛选 halo
├── build_ics.py               # Build IC files / 构建 IC 文件
├── filter_runlist.py          # Filter runlist to halos with existing ICs / 过滤出有 IC 的 halo
├── compute_L.py               # Compute angular momentum direction / 计算角动量方向
├── run_colt.py                # Run COLT radiative transfer / 运行 COLT 辐射转移
├── merge_catalog.py           # COLT output extraction + partial catalog merge / COLT output 提取 + partial catalog 合并
└── README.md

code/
├── lyc_aliases.sh             # Shell convenience aliases / shell 便捷别名
└── thesan_python/
    ├── colt_thesan.py             # IC file generation (with ParticleIDs) / IC 文件生成（含 ParticleIDs）
    ├── snapshot.py                # THESAN snapshot reader / THESAN snapshot 读取
    ├── groupcat.py                # Group catalog reader / Group catalog 读取
    ├── ini_THESAN.py              # Physical constants and cosmology / 物理常数和宇宙学计算
    └── util.py                    # Utility functions / 工具函数

Data directories (not in git) / 数据目录（不纳入 git）：
ics/           # COLT input files (pool, temporary in streaming mode) / COLT 输入文件（pool，streaming 模式下临时）
output/        # COLT output files (temporary in streaming mode) / COLT 输出文件（streaming 模式下临时）
catalogs/      # Final catalogs (pool, ion_XXX.hdf5) / 最终 catalog（pool）
tables/        # Runlist files / runlist 文件
run_configs/   # Per-halo COLT configs (temporary) / 每个 halo 的 COLT config（临时）
logs/          # SLURM logs / SLURM 日志
```

---

## Pipeline Workflow Detail / Pipeline 流程详解

Per-halo processing steps in `--dtm both` mode (recommended):

每个 halo 的处理流程（`--dtm both` 模式，推荐）：

```
1. Find/build IC (done once per halo) / 查找/构建 IC（只做一次）
   ├─ Normal mode: check for existing IC (find_existing_ic) → reuse if present, build otherwise
   │  正常模式：先查找已有 IC → 存在则复用，不存在则 build_ic_for_halo
   └─ EXISTING_ONLY mode: only find existing ICs, do not build new ones
      EXISTING_ONLY 模式：只查找已有 IC，不 build 新的

2. Read stellar mass from IC (pipeline-time Mstar ≥ 10^9.5 Msun → massive flag, decides mu/map/bin output)
   从 IC 读取恒星质量（pipeline-time Mstar ≥ 10^9.5 Msun → massive flag，决定是否输出 mu/map/bin）

3. If massive: compute angular momentum direction L (compute_L_for_halo); else L = (0,0,1), L_flag = "skipped"
   (L computed once, shared by both COLT runs)
   若 massive：计算角动量方向 L；否则 L = (0,0,1)，L_flag = "skipped"
   （L 计算只做一次，两次 COLT 共用）

4. Run COLT ×2 (sequential) / 运行 COLT × 2（顺序执行）
   ├─ DTM=auto: dust-to-metal = 0.9*(z/2)^(-1.92) → partial catalog: partial_snap121_dtm/
   └─ DTM=0: dust-free → partial catalog: partial_snap121_dustfree/

5. Extract results for each run (extract_colt_output) / 提取结果各一份

6. Clean up intermediate files (delete IC + COLT output dir + config yaml) / 清理中间文件

7. Record done log (gid + status: ok/skip/fail, in done_logs_pipeline_both/)
   记录 done log（gid + status，存在 done_logs_pipeline_both/）
   Both COLT runs must succeed for status = ok; otherwise status = fail (retry next round)
   两次 COLT 都 ok 才记为 ok，否则记 fail（下轮重试）
```

Each SLURM task has two phases:
- **Phase 1**: Process round-robin assigned halos (~8h for 8.4k halos)
- **Phase 2 (work stealing)**: Re-read all done logs, steal remaining unprocessed halos (~16h)

每个 SLURM task 分两阶段：
- **Phase 1**：处理 round-robin 分配的 halo（~8h，8.4k 个）
- **Phase 2（工作窃取）**：重新读取所有 done log，窃取剩余未处理的 halo（~16h）

After all tasks finish, `--merge` combines partial catalogs into the final `ion_XXX.hdf5`.

所有 task 完成后，`--merge` 将 partial catalogs 合并成最终的 `ion_XXX.hdf5`。

---

## Reading Catalog Examples / 读取 Catalog 示例

```python
import h5py
import numpy as np

with h5py.File("ion_121_dtm.hdf5", "r") as f:
    # --- Scalar data for all halos (same index) / 所有 halo 的标量数据（同一索引对应） ---
    gid    = f["gid"][:]           # (N,) group ID
    f_esc  = f["f_esc"][:]         # (N,) escape fraction / 逃逸分数
    M_stars = f["M_stars"][:]      # (N,) [1e10 Msun/h]
    L_hat  = f["L_hat"][:]         # (N, 3) angular momentum direction / 角动量方向

    # --- 31-bin data (pipeline-time massive halos only; use massive_gid as authoritative) ---
    massive_gid = f["massive_gid"][:]   # (M,)
    bin_f_esc   = f["bin_f_esc"][:]     # (M, 31)
    bin_edges   = f["bin_edges_eV"][:]  # (32,) energy bin edges / 能量 bin 边界

    # Look up 31-bin data for a specific halo / 查某个 halo 的 31-bin 数据
    j = np.searchsorted(massive_gid, target_gid)
    assert massive_gid[j] == target_gid, "halo not in massive_gid"
    bin_f_esc_j = bin_f_esc[j]          # (31,)

    # --- Per-star data (variable length, grouped by halo) / stars 数据（变长，按 halo 分组） ---
    stars_gid = f["stars/gid"][:]       # (S,) halos with stars data / 有 stars 的 halo
    if np.all(stars_gid[:-1] <= stars_gid[1:]):
        i = np.searchsorted(stars_gid, target_gid)
        assert i < len(stars_gid) and stars_gid[i] == target_gid, "halo not in stars/gid"
    else:
        i = {int(g): j for j, g in enumerate(stars_gid)}[int(target_gid)]
    s0, s1 = f["stars/offset"][i], f["stars/offset"][i + 1]
    Ndot_esc     = f["stars/Ndot_esc"][s0:s1]       # (n_star,) escaped photon rate / 逃逸光子率
    particle_ids = f["stars/particle_ids"][s0:s1]   # (n_star,) ParticleID
    age_star     = f["stars/age_star"][s0:s1]        # (n_star,) [Gyr]
```

---

## SLURM Resource Configuration / SLURM 资源配置

Current recommended settings (`pipeline_halo.slurm`):

当前推荐配置（`pipeline_halo.slurm`）：

| Parameter / 参数 | Value / 值 | Description / 说明 |
|------|-----|------|
| `cpus-per-task` | 16 | 16 CPUs per task (one per concurrent COLT) / 每个 task 16 个 CPU |
| `N_PARALLEL` | 16 | 16 concurrent COLT processes per task / 每个 task 同时跑 16 个 COLT |
| `mem-per-cpu` | 4000 MB | 4 GB × 16 = 64 GB/task |
| `time` | 12:00:00 | 12h limit (fits both ou_mki 14d and mit_normal 12h) / 12 小时（同时适合两个 partition） |
| `array` | 0-445 | 446 tasks per batch; batches chained via TASK_ID_OFFSET / 每批 446 task，通过 TASK_ID_OFFSET 链式提交 |
| `NUM_TASKS_TOTAL` | 4460 | 10 batches × 446 = 4460 effective tasks / 10 批 × 446 = 4460 个有效 task |
| `constraint` | rocky8 | Requires Rocky8 (GLIBC ≥ 2.28) to run COLT / 需要 Rocky8 才能运行 COLT |
| `partition` | ou_mki,mit_normal | Avoid preempt partitions (tasks get starved) / 避免 preempt 分区（任务会饿死） |

**Benchmark conclusion / 基准测试结论：** COLT OMP efficiency drops linearly with thread count (6% at 16 threads), so multi-threading is useless. Instead, we run N_PARALLEL=16 independent single-threaded COLT instances per task — each gets 1 dedicated CPU with no contention. This achieves 16× throughput per SLURM task while staying within MaxSubmitJobs=500 limit (fewer tasks needed).

COLT OMP 效率随线程数线性下降（16T 仅 6%），多线程无用。改为每个 task 跑 N_PARALLEL=16 个独立单线程 COLT 实例，每个 COLT 独占 1 CPU，无竞争。单 task 吞吐量提高 16×，同时减少所需 task 数量，绕过 MaxSubmitJobs=500 限制。

**Partition notes / 分区注意事项：**
- `ou_mki`: 14-day time limit, dedicated nodes / 14 天时限，专用节点
- `mit_normal`: 12-hour time limit, shared cluster / 12 小时时限，共享集群
- `ou_mki_preempt` / `mit_preemptable`: **DO NOT USE** — tasks get starved on overloaded nodes (observed load=253 on 64-CPU nodes, tasks stuck for 18h+) / **不要使用** — 任务会被饿死
- When submitting with `--time=12:00:00`, jobs can run on BOTH partitions; `--time=24:00:00` only fits `ou_mki` / 12h 时限可同时用两个分区

---

## Notes / 注意事项

- **Streaming vs Batch**: Streaming pipeline minimizes disk usage (intermediate files deleted per-halo) — suitable for large-scale runs. Batch pipeline retains intermediate files — suitable for debugging.
  **Streaming vs Batch**：Streaming pipeline 磁盘占用极小（每个 halo 处理完即删），适合大规模运行。Batch pipeline 保留中间文件，适合调试。

- **Stars + ParticleIDs**: The IC file stores each star's ParticleID from the snapshot. In the catalog, use `stars/particle_ids[stars/offset[i]:stars/offset[i+1]]` for halo `stars/gid[i]`; these IDs can be mapped back to snapshot data. COLT itself does not output ParticleIDs — they are extracted from the IC after COLT runs, before the IC is deleted.
  **Stars + ParticleIDs**：IC 文件中保存了每颗星在 snapshot 中的 ParticleID。Catalog 中对 `stars/gid[i]` 这个 halo，用 `stars/particle_ids[stars/offset[i]:stars/offset[i+1]]` 读取对应 ParticleID，可 map 回 snapshot 数据。COLT 本身不输出 ParticleID，需要在 COLT 跑完后、删除 IC 之前从 IC 文件中提取。

- **IC reuse**: In normal mode, the pipeline first checks whether an IC already exists; if so, it reuses it directly to avoid redundant builds.
  **IC 复用**：正常模式下会先检查 IC 是否已存在，存在则直接使用，避免重复 build。

- **Done log status**: Only `ok` status is considered complete. `skip` (no IC in EXISTING_ONLY mode) and `fail` halos are retried in the next run.
  **Done log 状态**：只有 `ok` 状态被视为已完成。`skip`（EXISTING_ONLY 模式下无 IC）和 `fail` 的 halo 在下次运行时会被重新处理。

- **Cameras disabled**: Cameras are turned off to save space and time. To generate visualizations, re-run specific halos separately.
  **Camera 已关闭**：Aaron 建议关闭 camera 以节省空间和时间。需要可视化时可对少量 halo 单独重跑。

- **Storage threshold**: Map, mu, and 31-bin data are stored for pipeline-time massive halos, nominally Mstar ≥ 10^9.5 M☉ (≈3.16e9). Use `massive_gid` as the authoritative index for detailed products, especially after post-merge `M_stars` provenance corrections.
  **存储阈值**：Map、mu、31-bin 数据只存 pipeline-time massive halos，名义阈值为 Mstar ≥ 10^9.5 M☉（≈3.16e9）。读取详细数据时以 `massive_gid` 为准，尤其是在 post-merge `M_stars` provenance 修正之后。

- **Resuming**: `pipeline_halo` uses done logs — simply resubmit after preemption/timeout.
  **断点续跑**：pipeline_halo 有 done log，preempt/timeout 后直接重新提交即可。

- **Full restart**: Delete done logs, partial catalogs, and IC files (see "Full restart" section above).
  **完全重跑**：需要删除 done log、partial catalogs、IC 文件（见上方"完全重新运行"章节）。

- **Estimated catalog size**: ~240 GB per snapshot per DTM config. Dominated by massive halo map/mu/bin arrays; the 33.8M small halos (1-9 stars) only add ~6 GB of scalar data.
  **Catalog 大小估算**：每个 DTM 配置约 ~240 GB/快照。大头是 massive halo 的 map/mu/bin 数组；33.8M 个小 halo（1-9 stars）仅增加 ~6 GB 标量数据。

- **Never run heavy I/O on login node**: Merge, runlist generation, and any HDF5-heavy operations must be submitted as SLURM jobs. Login nodes have NFS and will hang (D state).
  **绝不在登录节点跑重 I/O**：merge、runlist 生成等 HDF5 密集操作必须提交为 SLURM job。登录节点经 NFS 会卡死（D 状态）。

- **Partial file overwrite bug (FIXED)**: `batch_idx` must resume from max existing batch_idx + 1 when a task restarts. Never resubmit jobs with same task IDs without verifying partial files won't be overwritten.
  **Partial 文件覆盖 bug（已修复）**：task 重启时 `batch_idx` 必须从已有最大值 +1 开始。绝不在未验证的情况下用相同 task ID 重新提交。

- **CG (COMPLETING) stuck state**: Cancelled jobs with COLT subprocesses may remain in COMPLETING state indefinitely. This blocks SLURM job slots but cannot be fixed by users — requires admin intervention or UnkillableStepTimeout.
  **CG（COMPLETING）卡住**：取消带 COLT 子进程的 job 可能永久停在 COMPLETING 状态。占用 job 槽位但用户无法修复，需要管理员干预。
