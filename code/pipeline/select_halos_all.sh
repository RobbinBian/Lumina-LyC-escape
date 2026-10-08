#!/bin/bash
# Submit step1 (select_halos) for all snapshots individually
# Each snapshot gets its own SLURM job to avoid OOM

set -euo pipefail

PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
cd "${PIPELINE_DIR}"

# Snapshots available on MIT: 8-121
for snap in {8..121}; do
    # Check if runlist already exists
    RUNLIST="$HOME/project/LyC/tables/runlist_snap$(printf '%03d' $snap).tsv"
    if [[ -f "$RUNLIST" ]]; then
        echo "[SKIP] snap $snap - runlist already exists"
        continue
    fi

    echo "[SUBMIT] snap $snap"
    sbatch --export=ALL,SNAP=$snap select_halos.slurm

    # Avoid overwhelming the scheduler
    sleep 0.5
done

echo "[DONE] Submitted all missing snapshots"
