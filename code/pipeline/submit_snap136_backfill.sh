#!/bin/bash
# Submit snap136 backfill tasks without exceeding the user's queue cap.
#
# The current ion_136_{dtm,dustfree}.hdf5 catalogs are complete merges of the
# existing partials, but the partials cover only ~48.5% of runlist_snap136.npy.
# Re-running the 50 block-cyclic tasks in DTM=both mode is safe: pipeline_halo.py
# skips gids that already exist in both partial catalogs and only writes new
# checkpoint fragments for missing gids.

set -euo pipefail

U=${USER:-yuanbian}
PIPE_DIR="$HOME/project/LyC/code/pipeline"
MAX_TOTAL=${MAX_TOTAL:-490}
N_SUBMIT=${N_SUBMIT:-10}
SNAP=136
NUM_TASKS_TOTAL=50
COLT_EXE=${COLT_EXE:-/home/yuanbian/colt/colt_nompi}

cd "$PIPE_DIR"

total=$(squeue -u "$U" -h -r 2>/dev/null | wc -l)
room=$(( MAX_TOTAL - total ))
if (( room <= 0 )); then
    echo "[INFO] queue total=${total}, room=0; no submission"
    exit 0
fi

limit=$(( room < N_SUBMIT ? room : N_SUBMIT ))
active_tasks=$(
    squeue -u "$U" -h -r --name=ps136 -o "%i" 2>/dev/null \
    | sed -E 's/.*_\\[?([0-9]+).*/\\1/' \
    | sort -n | uniq
)

declare -A active=()
for t in $active_tasks; do
    [[ "$t" =~ ^[0-9]+$ ]] && active[$t]=1
done

tasks=()
for t in $(seq 0 $((NUM_TASKS_TOTAL - 1))); do
    if [[ -z "${active[$t]:-}" ]]; then
        tasks+=("$t")
    fi
    if (( ${#tasks[@]} >= limit )); then
        break
    fi
done

if (( ${#tasks[@]} == 0 )); then
    echo "[INFO] no available snap136 backfill tasks to submit"
    exit 0
fi

array=$(IFS=,; echo "${tasks[*]}")
echo "[INFO] queue total=${total}, room=${room}; submitting ps136 tasks ${array}"
sbatch --job-name=ps136 \
    --export=ALL,SNAP=${SNAP},DTM=both,NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL},COLT_EXE=${COLT_EXE},MAX_ROUNDS=1,SKIP_PHASE2=0 \
    --array="${array}" pipeline_halo.slurm
