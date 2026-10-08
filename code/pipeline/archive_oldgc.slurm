#!/bin/bash
# Archive everything produced against the pre-June-2026 group catalog, before
# the full re-run against the current one overwrites any of it.
#
# Destination is group storage because neither home (195G quota, ~147G free)
# nor the pool (227G free) can hold the ~641G of catalogs.
#
# This job only COPIES.  Nothing is deleted here; freeing the pool is a
# separate, explicitly confirmed step.
#SBATCH --job-name=archoldgc
#SBATCH --output=/home/yuanbian/project/LyC/logs/archive_oldgc_%j.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/archive_oldgc_%j.err
#SBATCH --partition=ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00

set -euo pipefail

DEST=/orcd/data/mvogelsb/001/yuanbian/LyC_oldgc_archive_2026-07-29
mkdir -p "$DEST"

cat > "$DEST/README.txt" <<'EOF'
LyC catalogs and inputs built against the PRE-June-2026 Lumina group catalog.

Why this exists
---------------
Between 2026-06-08 and 06-20 the group catalogs under
  Flagship_new/output/fof_subhalo_tab_*.hdf5
were replaced by symlinks into
  /orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75/group_files/
which is a separate FOF+SUBFIND run.  The two versions disagree substantially:
for snap 036, only 38% of Group_M_Crit200 values match, the 90th percentile of
|dlog10 M_200| is 0.35 dex, and 15.4% of halos fall in a different mass bin.
The original files were overwritten by the symlinks and no longer exist.

Everything in this archive was produced against the OLD catalog and is
internally self-consistent with it.  It is being kept because the project is
re-running COLT against the CURRENT catalog, which overwrites the products in
/orcd/pool/008/yuanbian/LyC/.

Verified vintage as of 2026-07-29 (see code/analysis/_diag_groupcat_vintage.py
and _diag_runtime_vintage.py):
  snap 036/057/092/121 : old-vintage COLT + old-vintage halo properties, consistent
  snap 097             : new-vintage throughout, consistent
  snap 074             : CROSSED - old-vintage COLT, new-vintage halo properties
                         (25.3% of its halos, 20.8% of its intrinsic budget, have
                          no star particles in the current catalog yet Ndot_int>0)

Contents
--------
  catalogs/   merged per-snapshot catalogs, ion_{snap}_{dtm,dustfree}.hdf5
              (plus the older *.pre_backfill_bak copies)
  tables/     runlists (built 2026-05-05 from the OLD catalog) and done-logs.
              The done-logs are the record of which gids were computed; they
              must NOT be reused by the re-run, or every task will skip.
EOF

echo "[$(date)] archiving catalogs"
rsync -a --info=progress2 --no-inc-recursive \
    /orcd/pool/008/yuanbian/LyC/catalogs/ "$DEST/catalogs/"

echo "[$(date)] archiving runlists and done-logs"
rsync -a --info=progress2 --no-inc-recursive \
    --include='runlist_snap*.npy' --include='runlist_snap*.tsv' \
    --include='done_logs*/' --include='done_logs*/**' \
    --include='*refill_gids.txt' --include='audit_missing_*.npz' \
    --exclude='*' \
    /home/yuanbian/project/LyC/tables/ "$DEST/tables/"

echo "[$(date)] sizes"
du -sh "$DEST"/* 2>/dev/null || true

echo "[$(date)] verifying catalogs by checksum"
rsync -a --checksum --dry-run --itemize-changes \
    /orcd/pool/008/yuanbian/LyC/catalogs/ "$DEST/catalogs/" > "$DEST/verify_catalogs.txt" 2>&1 || true
if [ -s "$DEST/verify_catalogs.txt" ]; then
    echo "MISMATCH: the following differ after copy"
    cat "$DEST/verify_catalogs.txt"
    exit 1
fi
echo "[$(date)] verified clean - archive complete"
