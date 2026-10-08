#!/bin/bash
#SBATCH --job-name=pipeline
#SBATCH --output=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.out
#SBATCH --error=/home/yuanbian/project/LyC/logs/pipeline_%A_%a.err
#SBATCH --partition=ou_mki,mit_normal,ou_mki_preempt,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=rocky8
# 2026-07-26: range extended 1447 -> 1460. Tasks landing on node1448-1458
# sat for hours with ~0 CPU and SLURM never even created their output file
# (a diagnostic job printed nothing in 1h on node1452, but ran and wrote
# output within 10s on node1412). Those nodes cannot write to the pool.
#SBATCH --exclude=node[1431-1460]
#SBATCH --mem-per-cpu=1500
#SBATCH --time=12:00:00
#SBATCH --array=0-445
#SBATCH --export=ALL

# =============================================================================
# Streaming per-halo pipeline: build IC -> compute L -> COLT -> extract -> cleanup
#
# Each task processes multiple halos with --n-parallel concurrent COLT processes.
# Halos are assigned block-cyclic (blocks of 1000 GIDs, cycled across tasks)
# for I/O locality + load balance.  Done logs enable safe restart if preempted.
#
# Batch submission (to work around MaxSubmitJobs=500 SLURM limit):
#   The array is 0-445 (446 tasks per batch). TASK_ID_OFFSET shifts the
#   effective task_id so each batch covers a different halo subset.
#   Auto-resubmit chains batches: offset 0 → 446 → 892 → ... → 4014.
#   When all 10 batches finish one round, a new round starts if halos remain.
#
# Usage:
#   sbatch --export=ALL,SNAP=121,DTM=both pipeline_halo.slurm        # RECOMMENDED
#   sbatch --export=ALL,SNAP=121,DTM=auto pipeline_halo.slurm        # formula DTM only
#   sbatch --export=ALL,SNAP=121,DTM=0 pipeline_halo.slurm           # dust-free only
#   # Custom total tasks (default 4460 = 10 batches of 446):
#   sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_TOTAL=8920 pipeline_halo.slurm
#   # Consume existing ICs only (when disk is full):
#   sbatch --export=ALL,SNAP=121,DTM=both,EXISTING_ONLY=1 pipeline_halo.slurm
#   # Override task count for re-submitting individual tasks:
#   sbatch --export=ALL,SNAP=121,DTM=both,NUM_TASKS_OVERRIDE=4460 --array=10,42 pipeline_halo.slurm
#
# After all tasks complete, merge partial catalogs:
#   python pipeline_halo.py --snap 121 --merge --dtm both   # merges both dtm + dustfree
#   python pipeline_halo.py --snap 121 --merge --dtm auto   # merges dtm only
# =============================================================================

set -euo pipefail

# Trap SIGTERM (sent by SLURM on timeout) so bash doesn't die before resubmit.
# Without this, SLURM kills the entire process group and the resubmit section
# never runs.  The trap lets bash survive; the Python child still gets killed.
trap 'echo "[TIMEOUT] Received SIGTERM, will proceed to resubmit"' TERM

SNAP=${SNAP:?"Error: SNAP not set. Use: sbatch --export=ALL,SNAP=121,DTM=auto pipeline_halo.slurm"}
DTM=${DTM:-auto}  # auto = formula, 0 = dust-free, or explicit float
PIPELINE_DIR="$HOME/project/LyC/code/pipeline"

# Load modules
. /etc/profile.d/modules.sh
source ~/colt/colt_env.sh 2>/dev/null || true

# Environment
export HDF5_USE_FILE_LOCKING=FALSE

# OpenMPI 4.1.4 (spack build with SLURM/PMI support; 4.1.2 mpirun is broken on compute nodes)
export OMPI_MPIRUN="/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/bin/mpirun"

# Batch submission: 446-task array batches with TASK_ID_OFFSET
# Total effective tasks = NUM_TASKS_TOTAL (default 4460 = 10 batches × 446).
# Effective task_id = SLURM_ARRAY_TASK_ID + TASK_ID_OFFSET.
# Auto-resubmit chains batches, incrementing offset by 446 each time.
TASK_ID_OFFSET=${TASK_ID_OFFSET:-0}
NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL:-4460}
TASK_ID=$(( SLURM_ARRAY_TASK_ID + TASK_ID_OFFSET ))
NUM_TASKS="${NUM_TASKS_OVERRIDE:-${NUM_TASKS_TOTAL}}"
BATCH_SIZE="${SLURM_ARRAY_TASK_COUNT}"

# Parallel COLT processes per task.
# With cpus-per-task=16 and N_PARALLEL=16: each COLT gets 1 dedicated CPU.
# No CPU contention (unlike NP=4 with 2 CPUs which had 4× slowdown).
# Throughput scales linearly: 16 concurrent halos per job.
N_PARALLEL=${N_PARALLEL:-16}

# Existing-only mode: only process halos with existing IC files
EXISTING_ONLY=${EXISTING_ONLY:-0}
EXISTING_FLAG=""
[[ "$EXISTING_ONLY" -eq 1 ]] && EXISTING_FLAG="--existing-only"

# Skip Phase 2 (work stealing): useful for Round 2+ where Phase 1 alone covers all halos
SKIP_PHASE2=${SKIP_PHASE2:-0}
PHASE2_BATCH_SIZE="${BATCH_SIZE}"
[[ "$SKIP_PHASE2" -eq 1 ]] && PHASE2_BATCH_SIZE=0

# Keep-ICs mode: don't delete IC files after COLT (for concurrent DTM+dustfree)
KEEP_ICS=${KEEP_ICS:-0}
KEEP_ICS_FLAG=""
[[ "$KEEP_ICS" -eq 1 ]] && KEEP_ICS_FLAG="--keep-ics"

# Daemon mode: persistent COLT process (~20% faster for small halos)
USE_DAEMON=${USE_DAEMON:-0}  # DISABLED: COLT has heap corruption bug in daemon mode (malloc invalid size on 2nd halo)
DAEMON_FLAG=""
[[ "$USE_DAEMON" -eq 1 ]] && DAEMON_FLAG="--use-daemon"

# COLT executable override (e.g. NO_MPI build). Empty = pipeline default (MPI colt).
COLT_EXE_ARG=""
[[ -n "${COLT_EXE:-}" ]] && COLT_EXE_ARG="--colt-exe ${COLT_EXE}"

# Simulation path override (e.g. snap24's private mirror dir, missing snap_024.hdf5
# wrapper in the shared Flagship_new/output/ tree). Empty = config.get_simpath(snap).
SIMPATH_ARG=""
[[ -n "${SIMPATH:-}" ]] && SIMPATH_ARG="--simpath ${SIMPATH}"

# Targeted GID-file override (e.g. one-sided dtm/dustfree refill). Empty = full runlist.
GID_FILE_ARG=""
[[ -n "${GID_FILE:-}" ]] && GID_FILE_ARG="--gid-file ${GID_FILE}"
TABLES_DIR_ARG=""
[[ -n "${TABLES_DIR:-}" ]] && TABLES_DIR_ARG="--tables-dir ${TABLES_DIR}"
# Private catalogs dir. Isolates BOTH the partial_snap*/ subdirs and the merged
# ion_*.hdf5 output, so a re-run against a different group catalog cannot
# overwrite the existing catalog before its replacement has been verified.
CATALOGS_DIR_ARG=""
[[ -n "${CATALOGS_DIR:-}" ]] && CATALOGS_DIR_ARG="--catalogs-dir ${CATALOGS_DIR}"

echo "[INFO] Effective task: ${TASK_ID} / ${NUM_TASKS} (array=${SLURM_ARRAY_TASK_ID}, offset=${TASK_ID_OFFSET})"
echo "[INFO] Snapshot: ${SNAP}"
echo "[INFO] CPUs: ${SLURM_CPUS_PER_TASK}, parallel: ${N_PARALLEL}"
echo "[INFO] DTM: ${DTM}"
echo "[INFO] Existing-only: ${EXISTING_ONLY}"
echo "[INFO] Keep-ICs: ${KEEP_ICS}"
echo "[INFO] Hostname: $(hostname)"

cd "${PIPELINE_DIR}"

# Use conda astro env (has mpire, h5py, numpy, etc.)
PYTHON="$HOME/.conda/envs/astro/bin/python3"

# Lightweight resource monitor: sample RSS + load every 60s for post-hoc analysis.
# Output goes to /tmp first (avoids Lustre overhead), copied to logs at the end.
MONITOR_LOG="/tmp/resource_monitor_${TASK_ID}.log"
(while true; do
    printf "%s RSS_KB=%s LOAD=%s\n" "$(date +%s)" \
        "$(ps -o rss= -p $$ 2>/dev/null || echo 0)" \
        "$(cut -d' ' -f1-3 /proc/loadavg)"
    sleep 60
done > "${MONITOR_LOG}") &
MONITOR_PID=$!

# Run Python in background + wait so the SIGTERM trap can fire.
# Without &/wait, bash blocks in the foreground child and the trap handler
# doesn't execute until after the child exits — but SLURM kills bash too.
"${PYTHON}" pipeline_halo.py \
    --snap "${SNAP}" \
    --dtm "${DTM}" \
    --task-id "${TASK_ID}" \
    --num-tasks "${NUM_TASKS}" \
    --batch-size "${PHASE2_BATCH_SIZE}" \
    --n-parallel "${N_PARALLEL}" \
    ${EXISTING_FLAG} \
    ${KEEP_ICS_FLAG} \
    ${DAEMON_FLAG} \
    ${COLT_EXE_ARG} \
    ${GID_FILE_ARG} \
    ${TABLES_DIR_ARG} \
    ${CATALOGS_DIR_ARG} \
    ${SIMPATH_ARG} \
    --verbose &
PY_PID=$!
wait $PY_PID || true  # wait returns non-zero on SIGTERM; || true prevents set -e exit

# Stop monitor and save log
kill $MONITOR_PID 2>/dev/null
cp "${MONITOR_LOG}" "$HOME/project/LyC/logs/" 2>/dev/null

# ---- Auto-resubmit: chains batches, then rounds ----
# Array task 0 (not effective task 0) submits the chain job.
# Flow: batch offset 0 → 446 → 892 → ... → done check → next round if needed.
# MAX_ROUNDS prevents infinite loops. Done logs ensure no duplicate work.
ROUND=${ROUND:-1}
MAX_ROUNDS=${MAX_ROUNDS:-1}  # 2026-06-01 disable auto-chain; rely on watchdog top-up
NEXT_OFFSET=$(( TASK_ID_OFFSET + BATCH_SIZE ))

if [[ "${SLURM_ARRAY_TASK_ID}" -eq 0 && "${ROUND}" -lt "${MAX_ROUNDS}" ]]; then
    echo "[RESUBMIT] Batch offset=${TASK_ID_OFFSET}, next_offset=${NEXT_OFFSET}, total=${NUM_TASKS_TOTAL}"
    echo "[RESUBMIT] Submitting chain job after this batch finishes..."

    # No --dependency: chain runs immediately. Done-log filter handles dedup,
    # and NEXT_OFFSET assigns DIFFERENT GIDs to new batch (no collision with
    # still-running tasks).  Previous --dependency=afterany caused chain to
    # stall indefinitely when even one array task was stuck PENDING.
    sbatch --job-name="resub_s${SNAP}" \
        --partition="${SLURM_JOB_PARTITION}" \
        --constraint=rocky8 \
        --nodes=1 --ntasks=1 --cpus-per-task=1 \
        --mem-per-cpu=8000 \
        --time=01:00:00 \
        --output="$HOME/project/LyC/logs/resubmit_${SNAP}_%j.out" \
        --error="$HOME/project/LyC/logs/resubmit_${SNAP}_%j.err" \
        --wrap="
            # --- Check done-log progress ---
            # Respect TABLES_DIR isolation (backfill campaigns use a private
            # tables dir; falling back to production paths here would make the
            # chain count against the wrong runlist/done-logs).
            TDIR=\"${TABLES_DIR:-$HOME/project/LyC/tables}\"
            if [[ \"${DTM}\" == \"both\" ]]; then
                DONE_DIR=\"\${TDIR}/done_logs_pipeline_both\"
            elif [[ \"${DTM}\" == \"0\" || \"${DTM}\" == \"0.0\" ]]; then
                DONE_DIR=\"\${TDIR}/done_logs_pipeline_dustfree\"
            else
                DONE_DIR=\"\${TDIR}/done_logs_pipeline_dtm\"
            fi
            SNAP_PAD=\$(printf '%03d' ${SNAP})
            eval \$(cat \${DONE_DIR}/done_snap\${SNAP_PAD}_*.tsv 2>/dev/null | awk -F'\t' 'NR>1 {status[\$1]=\$2} END {for (g in status) {if (status[g]==\"ok\") ok++; else if (status[g]==\"skip\") skip++}; printf \"TOTAL_OK=%d TOTAL_SKIP=%d\", ok+0, skip+0}')
            TOTAL_DONE=\$(( TOTAL_OK + TOTAL_SKIP ))

            # Fast path: read .npy GID count; fallback to TSV awk
            NPY=\"\${TDIR}/runlist_snap\${SNAP_PAD}.npy\"
            if [[ -f \"\${NPY}\" ]]; then
                TOTAL_HALOS=\$($HOME/.conda/envs/astro/bin/python3 -c \"import numpy as np; print(len(np.load('\${NPY}')))\")
            else
                RUNLIST=\"\${TDIR}/runlist_snap\${SNAP_PAD}.tsv\"
                TOTAL_HALOS=\$(awk -F'\t' 'NR>1 && \$3+0 >= 1 {n++} END {print n+0}' \"\${RUNLIST}\")
            fi
            echo \"[CHECK] ok=\${TOTAL_OK} skip=\${TOTAL_SKIP} done=\${TOTAL_DONE} total=\${TOTAL_HALOS}\"

            if [[ \${TOTAL_DONE} -ge \${TOTAL_HALOS} ]]; then
                echo \"[DONE] All halos processed! No resubmit needed.\"
            elif [[ ${NEXT_OFFSET} -lt ${NUM_TASKS_TOTAL} ]]; then
                # More batches in this round — submit next batch
                echo \"[RESUBMIT] Next batch: offset=${NEXT_OFFSET} (round ${ROUND})\"
                cd $HOME/project/LyC/code/pipeline
                sbatch --export=ALL,SNAP=${SNAP},DTM=${DTM},TASK_ID_OFFSET=${NEXT_OFFSET},NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL},ROUND=${ROUND},MAX_ROUNDS=${MAX_ROUNDS},SKIP_PHASE2=${SKIP_PHASE2},COLT_EXE=${COLT_EXE},GID_FILE=${GID_FILE:-},TABLES_DIR=${TABLES_DIR:-},CATALOGS_DIR=${CATALOGS_DIR:-},SIMPATH=${SIMPATH:-} pipeline_halo.slurm
            else
                # All batches done this round — start new round from offset 0
                echo \"[RESUBMIT] Round ${ROUND} complete. \$(( TOTAL_HALOS - TOTAL_DONE )) halos remaining. Starting round \$(( ${ROUND} + 1 )).\"
                cd $HOME/project/LyC/code/pipeline
                sbatch --export=ALL,SNAP=${SNAP},DTM=${DTM},TASK_ID_OFFSET=0,NUM_TASKS_TOTAL=${NUM_TASKS_TOTAL},ROUND=\$(( ${ROUND} + 1 )),MAX_ROUNDS=${MAX_ROUNDS},SKIP_PHASE2=${SKIP_PHASE2},COLT_EXE=${COLT_EXE},GID_FILE=${GID_FILE:-},TABLES_DIR=${TABLES_DIR:-},CATALOGS_DIR=${CATALOGS_DIR:-},SIMPATH=${SIMPATH:-} pipeline_halo.slurm
            fi
        "
fi

echo "[DONE] Task ${TASK_ID} (array=${SLURM_ARRAY_TASK_ID}, offset=${TASK_ID_OFFSET}) completed (round ${ROUND})"