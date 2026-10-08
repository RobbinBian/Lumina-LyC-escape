#!/usr/bin/env bash
set -euo pipefail

# Backfill Fig. 12 supplement tasks without exceeding the user's submit limit.
# This submits single array elements as slots become available.  It does not
# merge catalogs; partial files are enough for the direct-partial plotting path.

PIPELINE_DIR="/home/yuanbian/project/LyC/code/pipeline"
STATE_FILE="/home/yuanbian/project/LyC/logs/fig12_supplement_submitted_tasks.tsv"
LOG_FILE="/home/yuanbian/project/LyC/logs/fig12_supplement_backfill_submitter.log"

SNAPS=(036 057 080 121)
NUM_TASKS=59
COLT_EXE=${COLT_EXE:-/orcd/home/002/yuanbian/colt/colt_nompi_live}
MAX_SUBMIT=500
SAFETY_MARGIN=8
SLEEP_SECONDS=300

mkdir -p "$(dirname "${STATE_FILE}")"
touch "${STATE_FILE}"

already_submitted() {
    local snap="$1"
    local task="$2"
    awk -v s="${snap}" -v t="${task}" '$1 == s && $2 == t {found=1} END {exit !found}' "${STATE_FILE}"
}

record_submitted() {
    local snap="$1"
    local task="$2"
    local jobid="$3"
    printf "%s\t%s\t%s\t%s\n" "${snap}" "${task}" "${jobid}" "$(date -Is)" >> "${STATE_FILE}"
}

expanded_job_count() {
    squeue -r -u "${USER}" -h | wc -l
}

log() {
    printf "[%s] %s\n" "$(date -Is)" "$*" | tee -a "${LOG_FILE}"
}

cd "${PIPELINE_DIR}"
log "starting Fig12 supplement backfill submitter: NUM_TASKS=${NUM_TASKS}"

while true; do
    submitted_this_round=0
    total_remaining=0

    current_jobs=$(expanded_job_count)
    available=$((MAX_SUBMIT - SAFETY_MARGIN - current_jobs))
    if (( available < 0 )); then
        available=0
    fi

    for task in $(seq 0 $((NUM_TASKS - 1))); do
        for snap in "${SNAPS[@]}"; do
            if already_submitted "${snap}" "${task}"; then
                continue
            fi
            total_remaining=$((total_remaining + 1))
            if (( available <= 0 )); then
                continue
            fi

            set +e
            output=$(sbatch \
                --array="${task}" \
                --export=ALL,SNAP="${snap}",NUM_TASKS="${NUM_TASKS}",N_PARALLEL=1,COLT_EXE="${COLT_EXE}" \
                fig12_supplement.slurm 2>&1)
            status=$?
            set -e

            if (( status == 0 )); then
                jobid=$(printf "%s\n" "${output}" | awk '{print $NF}')
                record_submitted "${snap}" "${task}" "${jobid}"
                log "submitted snap=${snap} task=${task}/${NUM_TASKS} job=${jobid}"
                available=$((available - 1))
                submitted_this_round=$((submitted_this_round + 1))
            else
                log "submit blocked snap=${snap} task=${task}: ${output}"
                available=0
            fi
        done
    done

    if (( total_remaining == 0 )); then
        log "all Fig12 supplement tasks submitted"
        exit 0
    fi

    log "round done: submitted=${submitted_this_round}, remaining=${total_remaining}, current_jobs=${current_jobs}; sleeping ${SLEEP_SECONDS}s"
    sleep "${SLEEP_SECONDS}"
done
