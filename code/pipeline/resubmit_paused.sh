#!/bin/bash
# Resubmit the seven runs paused on 2026-07-31 so the snap 057 merge could get
# a node. Every one of them resumes from its done-log in tables_newgc, so the
# work already finished (074: 1.04M ok, 086: 7.27M, 102: 7.42M, 106: 7.68M) is
# not repeated.
#
# Skips anything already queued: the auto-resubmit chain leaves resub_s* checker
# jobs behind, and those put their array back on their own. Submitting on top of
# that would run two arrays over the same gids and the same partial directory.
set -uo pipefail

TBL=/home/yuanbian/project/LyC/tables_newgc
CAT=/orcd/pool/008/yuanbian/LyC/catalogs_newgc
COLT=/home/yuanbian/colt/colt_nompi
cd /home/yuanbian/project/LyC/code/pipeline

submit() {
    local name=$1 snap=$2 ntasks=$3 arr=$4 gidfile=${5:-}
    if squeue -u "$USER" -h -n "$name" -o "%i" 2>/dev/null | grep -q .; then
        echo "[skip] $name is already queued"
        return
    fi
    local gid_arg=""
    [[ -n "$gidfile" ]] && gid_arg=",GID_FILE=${gidfile}"
    for n in $arr $((arr/2)) 15; do
        out=$(sbatch --array=0-$((n-1)) --job-name="$name" \
            --export=ALL,SNAP=${snap},DTM=both,NUM_TASKS_TOTAL=${ntasks},MAX_ROUNDS=3,TABLES_DIR=${TBL},CATALOGS_DIR=${CAT},COLT_EXE=${COLT}${gid_arg} \
            pipeline_halo.slurm 2>&1)
        if grep -q Submitted <<<"$out"; then
            echo "[ok] $name array=$n -> $out"
            return
        fi
    done
    echo "[FAIL] $name could not be submitted: $out"
}

echo "=== resubmitting at $(date) ==="
submit ng74  74  4460 50
submit ng92  92  4300 50
submit ng111 111 4600 50
submit ng121 121 4500 50
submit pat86  86  1200 60 "${TBL}/patch_snap086.npy"
submit pat102 102 1200 60 "${TBL}/patch_snap102.npy"
submit pat106 106 1200 60 "${TBL}/patch_snap106.npy"

echo
echo "=== queue after resubmit ==="
squeue -u "$USER" -h -o "%j %T" | sort | uniq -c
