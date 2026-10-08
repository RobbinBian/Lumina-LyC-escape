#!/bin/bash
# =============================================================================
# Submit LyC pipeline for a given snapshot (chain-job approach)
#
# Steps run sequentially via SLURM dependencies:
#   step2 (build ICs) -> step2b (filter) -> step2c (compute L) -> merge -> step3 (run COLT)
#
# Each step may require multiple "waves" of submissions due to SLURM MaxSubmit=500.
# Waves chain automatically: wave1 completes -> chain job -> wave2 submits -> ...
# After the last wave of a step, the next step is chained automatically.
#
# Step 4 (catalog merge) is run manually after step3 completes:
#   python merge_catalog.py --snap <snap> --cleanup
#
# Usage:
#   ./submit_pipeline.sh <snap>               # full pipeline (from step2)
#   ./submit_pipeline.sh <snap> --from step2c # start from step2c (after step2b)
#   ./submit_pipeline.sh <snap> --from step3  # start from step3
#
# Environment overrides:
#   HPT_2C=40000 HPT_2=40000 HPT_3=1000 ./submit_pipeline.sh 121
#   MAX_WAVE=200 ./submit_pipeline.sh 121    # limit tasks per wave
#   PARTITION=ou_mki ./submit_pipeline.sh 121
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
SNAP=${1:?"Usage: $0 <snapshot> [--from step2c|step2|step3] [--check-job JOB_ID]"}
FROM_STEP="step2"
CHECK_JOB=""
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM_STEP="$2"; shift 2 ;;
        --check-job) CHECK_JOB="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SNAP_FMT=$(printf '%03d' "$SNAP")
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
TABLES_DIR="$HOME/project/LyC/tables"
SELF="${PIPELINE_DIR}/submit_pipeline.sh"

# Halos per SLURM array task (controls number of parallel tasks = ceil(N_halos / HPT))
# step2c/step2: each task uses 64 mpire workers internally -> ~2-3 hours per task
# step3: each task runs N_PARALLEL COLT processes -> needs fewer halos/task
HPT_2C=${HPT_2C:-20000}    # step2c: ~20k halos/task (parallel workers)
HPT_2=${HPT_2:-20000}      # step2:  ~20k halos/task (parallel workers)
HPT_3=${HPT_3:-200}        # step3:  ~200 halos/task (parallel COLT runs)
PARTITION=${PARTITION:-"ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable"}

# SLURM MaxSubmit=500: at most 500 jobs (array tasks) in the system at once.
# When total tasks > MAX_WAVE, we split into sequential waves that chain automatically.
# Reserve 3 slots for bookkeeping jobs (running chain + filter/merge + next chain).
MAX_WAVE=${MAX_WAVE:-497}

# Wave start index (set automatically by chain jobs for multi-wave submission)
BATCH_START=${BATCH_START:-0}

# Retry counter: incremented each time --check-job finds failures and re-submits.
# After MAX_RETRY attempts, STOP with error (does not silently advance).
# Check logs/check_*_%j.out and squeue for status.
RETRY_COUNT=${RETRY_COUNT:-0}
MAX_RETRY=${MAX_RETRY:-3}

SLURM_2C="compute_L.slurm"
SLURM_2="build_ics.slurm"
SLURM_3="run_colt.slurm"
PY_2C="compute_L.py"

# Lightweight options for merge/chain/filter bookkeeping jobs
CHAIN_SBATCH=(
    --partition="${PARTITION}"
    --constraint=rocky8
    --nodes=1 --ntasks=1 --cpus-per-task=1
    --mem-per-cpu=16000
    --time=01:00:00
)

# -----------------------------------------------------------------------------
# Determine runlist and count halos
# -----------------------------------------------------------------------------
if [[ "$FROM_STEP" == "step3" ]]; then
    # step3: use _step3.tsv (from step2c merge)
    RUNLIST="${TABLES_DIR}/runlist_snap${SNAP_FMT}_step3.tsv"
elif [[ "$FROM_STEP" == "step2c" ]]; then
    # step2c: prefer _ic.tsv (from step2b), fall back to step1 runlist
    RUNLIST_IC="${TABLES_DIR}/runlist_snap${SNAP_FMT}_ic.tsv"
    if [[ -f "$RUNLIST_IC" ]]; then
        RUNLIST="$RUNLIST_IC"
    else
        echo "[WARN] Filtered IC runlist not found, using full step1 runlist"
        RUNLIST="${TABLES_DIR}/runlist_snap${SNAP_FMT}.tsv"
    fi
else
    # step2: use step1 runlist
    RUNLIST="${TABLES_DIR}/runlist_snap${SNAP_FMT}.tsv"
fi

if [[ ! -f "$RUNLIST" ]]; then
    echo "[ERROR] Runlist not found: $RUNLIST"
    echo "        Run step1 first: python select_halos.py --snap $SNAP"
    exit 2
fi

NHALO=$(( $(wc -l < "$RUNLIST") - 1 ))

# -----------------------------------------------------------------------------
# Helper: submit a single job and return its ID
# -----------------------------------------------------------------------------
submit() {
    # Usage: JOB=$(submit <description> sbatch ...)
    local desc="$1"; shift
    local job_id
    job_id=$(sbatch "$@" | awk '{print $4}')
    echo "  [${desc}] Job ID: ${job_id}" >&2
    echo "$job_id"
}

# -----------------------------------------------------------------------------
# Helper: compute wave range
# Usage: eval "$(_wave_vars NTASKS)"
# Sets: WAVE_START, WAVE_END, WAVE_NUM, N_WAVES, IS_LAST_WAVE
# -----------------------------------------------------------------------------
_wave_vars() {
    local ntasks=$1
    local n_waves=$(( (ntasks + MAX_WAVE - 1) / MAX_WAVE ))
    local wave_end=$(( BATCH_START + MAX_WAVE - 1 ))
    [[ $wave_end -ge $ntasks ]] && wave_end=$(( ntasks - 1 ))
    local is_last=$( [[ $((wave_end + 1)) -ge $ntasks ]] && echo true || echo false )
    local wave_num=$(( BATCH_START / MAX_WAVE + 1 ))
    echo "WAVE_START=${BATCH_START} WAVE_END=${wave_end} WAVE_NUM=${wave_num} N_WAVES=${n_waves} IS_LAST_WAVE=${is_last}"
}

# -----------------------------------------------------------------------------
# Check previous job completion (when called with --check-job)
# All COMPLETED → advance to next step
# Failures      → retry (increment RETRY_COUNT)
# MAX_RETRY hit → stop with error (check logs/check_*_%j.out)
# -----------------------------------------------------------------------------
if [[ -n "$CHECK_JOB" ]]; then
    NFAIL=$(sacct -j "${CHECK_JOB}" --format=State -n -P \
        | grep -cE 'FAILED|TIMEOUT|CANCELLED|PREEMPTED|NODE_FAIL|OUT_OF_MEMORY' || true)

    if [[ "$NFAIL" -eq 0 ]]; then
        echo "[CHECK] Job ${CHECK_JOB}: all tasks COMPLETED."
        case "$FROM_STEP" in
            step2)
                echo "[ADVANCE] Running filter_runlist → step2c"
                cd "${PIPELINE_DIR}"
                python filter_runlist.py --snap "$SNAP"
                exec "${SELF}" "$SNAP" --from step2c
                ;;
            step2c)
                echo "[ADVANCE] Running merge → step3"
                cd "${PIPELINE_DIR}"
                python ${PY_2C} --snap "$SNAP" --merge
                exec "${SELF}" "$SNAP" --from step3
                ;;
            step3)
                echo "[DONE] All COLT tasks completed for snap ${SNAP}."
                echo "  Run step4 manually: python merge_catalog.py --snap ${SNAP} --cleanup"
                exit 0
                ;;
        esac
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [[ "$RETRY_COUNT" -ge "$MAX_RETRY" ]]; then
            echo "[ERROR] ${NFAIL} tasks still failing after ${MAX_RETRY} retries for ${FROM_STEP}. Stopping."
            echo "        Check: sacct -j ${CHECK_JOB} --format=JobID%20,State%12,Elapsed"
            exit 1
        fi
        echo "[RETRY ${RETRY_COUNT}/${MAX_RETRY}] Job ${CHECK_JOB}: ${NFAIL} tasks failed. Re-submitting ${FROM_STEP}."
    fi
    CHECK_JOB=""
fi

# -----------------------------------------------------------------------------
# Submit steps (with automatic wave splitting)
# -----------------------------------------------------------------------------
cd "${PIPELINE_DIR}"

case "$FROM_STEP" in

step2)
    NTASKS=$(( (NHALO + HPT_2 - 1) / HPT_2 ))
    eval "$(_wave_vars "$NTASKS")"

    echo "========================================"
    echo "  LyC Pipeline — Snapshot ${SNAP}"
    echo "========================================"
    echo "  Runlist : ${RUNLIST}"
    echo "  Halos   : ${NHALO}"
    echo "  step2   : ${NTASKS} tasks (~${HPT_2} halos/task), ${N_WAVES} wave(s)"
    echo "  Wave    : ${WAVE_NUM}/${N_WAVES} (tasks ${WAVE_START}..${WAVE_END})"
    echo "========================================"

    echo ""
    echo ">>> Step 2: Build ICs (wave ${WAVE_NUM}/${N_WAVES})"
    JOB_IC=$(submit "build_ics_w${WAVE_NUM}" \
        --export=ALL,SNAP="$SNAP",NUM_TASKS_OVERRIDE="$NTASKS" \
        --partition="${PARTITION}" \
        --array="${WAVE_START}-${WAVE_END}" \
        --job-name="ic_s${SNAP_FMT}_w${WAVE_NUM}" \
        "${SLURM_2}")

    if [[ "$IS_LAST_WAVE" == "true" ]]; then
        echo ""
        echo ">>> Check: verify build_ics completion → retry or advance to step2c"
        JOB_CHAIN=$(submit "check_ic" \
            --dependency="afterany:${JOB_IC}" \
            --job-name="chkic_s${SNAP_FMT}" \
            --output="logs/check_ic_${SNAP_FMT}_%j.out" \
            --error="logs/check_ic_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} ${SELF} ${SNAP} --from step2 --check-job ${JOB_IC}" \
            "${CHAIN_SBATCH[@]}")
    else
        NEXT_START=$((WAVE_END + 1))
        echo ""
        echo ">>> Chain: -> step2 wave $((WAVE_NUM + 1))"
        JOB_CHAIN=$(submit "chain->w$((WAVE_NUM+1))" \
            --dependency="afterany:${JOB_IC}" \
            --job-name="icnxt_s${SNAP_FMT}" \
            --output="logs/chain_ic_w${WAVE_NUM}_${SNAP_FMT}_%j.out" \
            --error="logs/chain_ic_w${WAVE_NUM}_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} BATCH_START=${NEXT_START} ${SELF} ${SNAP} --from step2" \
            "${CHAIN_SBATCH[@]}")
    fi
    ;;

step2c)
    NTASKS=$(( (NHALO + HPT_2C - 1) / HPT_2C ))
    eval "$(_wave_vars "$NTASKS")"

    echo "========================================"
    echo "  LyC Pipeline — Snapshot ${SNAP}"
    echo "========================================"
    echo "  Runlist : ${RUNLIST}"
    echo "  Halos   : ${NHALO}"
    echo "  step2c  : ${NTASKS} tasks (~${HPT_2C} halos/task), ${N_WAVES} wave(s)"
    echo "  Wave    : ${WAVE_NUM}/${N_WAVES} (tasks ${WAVE_START}..${WAVE_END})"
    echo "========================================"

    echo ""
    echo ">>> Step 2c: Compute L (wave ${WAVE_NUM}/${N_WAVES})"
    JOB_L=$(submit "compute_L_w${WAVE_NUM}" \
        --export=ALL,SNAP="$SNAP",NUM_TASKS_OVERRIDE="$NTASKS",INPUT_RUNLIST="${RUNLIST}" \
        --partition="${PARTITION}" \
        --array="${WAVE_START}-${WAVE_END}" \
        --job-name="L_s${SNAP_FMT}_w${WAVE_NUM}" \
        "${SLURM_2C}")

    if [[ "$IS_LAST_WAVE" == "true" ]]; then
        echo ""
        echo ">>> Check: verify compute_L completion → retry or advance to step3"
        JOB_CHAIN=$(submit "check_L" \
            --dependency="afterany:${JOB_L}" \
            --job-name="chkL_s${SNAP_FMT}" \
            --output="logs/check_L_${SNAP_FMT}_%j.out" \
            --error="logs/check_L_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} ${SELF} ${SNAP} --from step2c --check-job ${JOB_L}" \
            "${CHAIN_SBATCH[@]}")
    else
        NEXT_START=$((WAVE_END + 1))
        echo ""
        echo ">>> Chain: -> step2c wave $((WAVE_NUM + 1))"
        JOB_CHAIN=$(submit "chain->w$((WAVE_NUM+1))" \
            --dependency="afterany:${JOB_L}" \
            --job-name="Lnxt_s${SNAP_FMT}" \
            --output="logs/chain_L_w${WAVE_NUM}_${SNAP_FMT}_%j.out" \
            --error="logs/chain_L_w${WAVE_NUM}_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} BATCH_START=${NEXT_START} ${SELF} ${SNAP} --from step2c" \
            "${CHAIN_SBATCH[@]}")
    fi
    ;;

step3)
    NTASKS=$(( (NHALO + HPT_3 - 1) / HPT_3 ))
    eval "$(_wave_vars "$NTASKS")"

    echo "========================================"
    echo "  LyC Pipeline — Snapshot ${SNAP}"
    echo "========================================"
    echo "  Runlist : ${RUNLIST}"
    echo "  Halos   : ${NHALO}"
    echo "  step3   : ${NTASKS} tasks (~${HPT_3} halos/task), ${N_WAVES} wave(s)"
    echo "  Wave    : ${WAVE_NUM}/${N_WAVES} (tasks ${WAVE_START}..${WAVE_END})"
    echo "========================================"

    echo ""
    echo ">>> Step 3: Run COLT (wave ${WAVE_NUM}/${N_WAVES})"
    JOB_COLT=$(submit "run_colt_w${WAVE_NUM}" \
        --export=ALL,SNAP="$SNAP",NUM_TASKS_OVERRIDE="$NTASKS" \
        --partition="${PARTITION}" \
        --array="${WAVE_START}-${WAVE_END}" \
        --job-name="colt_s${SNAP_FMT}_w${WAVE_NUM}" \
        "${SLURM_3}")

    if [[ "$IS_LAST_WAVE" == "true" ]]; then
        echo ""
        echo ">>> Check: verify COLT completion → retry or done"
        JOB_CHAIN=$(submit "check_colt" \
            --dependency="afterany:${JOB_COLT}" \
            --job-name="chkcolt_s${SNAP_FMT}" \
            --output="logs/check_colt_${SNAP_FMT}_%j.out" \
            --error="logs/check_colt_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} ${SELF} ${SNAP} --from step3 --check-job ${JOB_COLT}" \
            "${CHAIN_SBATCH[@]}")
    else
        NEXT_START=$((WAVE_END + 1))
        echo ""
        echo ">>> Chain: -> step3 wave $((WAVE_NUM + 1))"
        JOB_CHAIN=$(submit "chain->w$((WAVE_NUM+1))" \
            --dependency="afterany:${JOB_COLT}" \
            --job-name="cnxt_s${SNAP_FMT}" \
            --output="logs/chain_colt_w${WAVE_NUM}_${SNAP_FMT}_%j.out" \
            --error="logs/chain_colt_w${WAVE_NUM}_${SNAP_FMT}_%j.err" \
            --wrap="RETRY_COUNT=${RETRY_COUNT} BATCH_START=${NEXT_START} ${SELF} ${SNAP} --from step3" \
            "${CHAIN_SBATCH[@]}")
    fi
    ;;

*)
    echo "[ERROR] Unknown step: ${FROM_STEP}  (choose: step2c | step2 | step3)"
    exit 1
    ;;
esac

echo ""
echo "[DONE] Submitted ${FROM_STEP} wave for snap ${SNAP} (tasks ${BATCH_START}+)."
echo "       Subsequent waves/steps submit automatically. Monitor: squeue -u \$USER"
echo ""
echo "  When step3 finishes, run step4 manually:"
echo "    python merge_catalog.py --snap ${SNAP} --cleanup"