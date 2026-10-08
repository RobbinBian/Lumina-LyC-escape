#!/bin/bash
# Pipeline watchdog: release held tasks + top up understaffed snaps.
# Submits with per-snap job names (ps<NN>) so we can count per snap.
# Usage: watchdog.sh
set +H
U=yuanbian
PIPE_DIR="$HOME/project/LyC/code/pipeline"
RLBASE="$HOME/project/LyC/tables"
DLOG="$HOME/project/LyC/tables/done_logs_pipeline_both"
PY="$HOME/.conda/envs/astro/bin/python3"
LOG="$HOME/project/LyC/logs/watchdog.log"
MIN_PER_SNAP=120    # resubmit snap if active < this (2026-06-03 aggressive)
ADD_TASKS=80        # how many to add per resubmit
MAX_TOTAL=490       # don't exceed this many queued
# 2026-05-26: FOCUS MODE — concentrate all compute on near-done snaps (85-99.9%) to
# finish + merge them first. High snaps 126-146 (6-17%, ~30M each remaining) PAUSED
# (their done-logs persist; re-add to resume). Re-add 126 131 136 141 146 when these finish.
SNAPS="136 141 102 106 66 80 86 126 131 146"  # 102/106 added: full rerun (incomplete catalogs deleted)
# COLT binary for production. NO_MPI build (libmpi=0): eliminates MPI_Init overhead
# for single-rank pipeline runs AND carries the content-validation cache fix.
# Revert to MPI by setting this to /home/yuanbian/colt/colt (or unset).
COLT_EXE=/home/yuanbian/colt/colt_nompi
ts() { date '+%Y-%m-%d %H:%M:%S'; }

# 1. Release held tasks
HELD=$(squeue -u $U -h -r -o "%i %r" 2>/dev/null | grep "launch failed" | awk '{print $1}')
if [ -n "$HELD" ]; then
    echo "$HELD" | xargs -r scontrol release 2>/dev/null
    echo "$(ts) released $(echo "$HELD" | wc -l) held" >> "$LOG"
fi

TOTAL=$(squeue -u $U -h -r 2>/dev/null | wc -l)
cd "$PIPE_DIR"

# 2. Grab idle mvogelsb (PI) nodes: submit to heaviest incomplete snap.
#    These RUN immediately (no fair-share), so they beat general-pool pending.
#    If at budget cap, cancel general PENDING tasks to free room for mvogelsb.
IDLE_CPU=$(sinfo -p sched_mit_mvogelsb -h -o "%C" 2>/dev/null | awk -F/ '{print $2}')
if [ -n "$IDLE_CPU" ] && [ "$IDLE_CPU" -ge 16 ]; then
    FIT=$(( IDLE_CPU / 16 ))
    room=$(( MAX_TOTAL - TOTAL ))
    if [ "$room" -lt "$FIT" ]; then
        # Free budget: cancel general-pool PENDING (not mvogelsb, not wdog)
        need=$(( FIT - room ))
        # Output includes job NAME (%j) so the grep -v actually excludes the
        # watchdog daemon ('wdog') and any mvogelsb tasks from cancellation.
        KILL=$(squeue -u $U -h -r -t PD -o "%i|%j|%P" 2>/dev/null | grep -v wdog | grep -v mvogel | grep -v merge | grep -v bash | awk -F'|' '{print $1}' | head -$need)
        if [ -n "$KILL" ]; then
            nk=$(echo "$KILL" | wc -l)
            echo "$KILL" | xargs -r scancel 2>/dev/null
            echo "$(ts) freed $nk general PD for mvogelsb" >> "$LOG"
            TOTAL=$(( TOTAL - nk ))
            room=$(( MAX_TOTAL - TOTAL ))
        fi
    fi
    n=$(( FIT < room ? FIT : room ))
    # pick the MOST STARVED incomplete snap (fewest tasks currently running),
    # so idle PI nodes go where they help most instead of always one snap.
    if [ "$n" -ge 1 ]; then
        best_snap=""; best_run=999999
        for snap in $SNAPS; do
            sp=$(printf '%03d' $snap)
            rl="$RLBASE/runlist_snap${sp}.npy"
            [ -f "$rl" ] || continue
            # cheap "is it ~done?" guard: skip if a merged catalog already exists
            [ -f "/orcd/pool/008/yuanbian/LyC/catalogs/ion_${sp}_dtm.hdf5" ] && continue
            run=$(squeue -u $U -h -r -t R --name=ps${snap} 2>/dev/null | wc -l)
            if [ "$run" -lt "$best_run" ]; then best_run=$run; best_snap=$snap; fi
        done
        if [ -n "$best_snap" ]; then
            snap=$best_snap
            sbatch --job-name=ps${snap} \
                --export=ALL,SNAP=${snap},DTM=both,NUM_TASKS_TOTAL=50,COLT_EXE=${COLT_EXE} \
                --array=0-$((n-1)) pipeline_mvogelsb.slurm >/dev/null 2>&1
            echo "$(ts) mvogelsb: ${IDLE_CPU} idle CPU -> snap${snap} (run=$best_run) +$n tasks" >> "$LOG"
            TOTAL=$(( TOTAL + n ))
        fi
    fi
fi

# 3. Per-snap top-up (general pool)
for snap in $SNAPS; do
    sp=$(printf '%03d' $snap)
    # skip if a merged catalog already exists (snap is done). Mirrors the mvogelsb
    # guard above. Without this, merge deletes the done-logs on completion, so this
    # loop sees done=0 -> remain=total and needlessly re-queues already-merged snaps.
    [ -f "/orcd/pool/008/yuanbian/LyC/catalogs/ion_${sp}_dtm.hdf5" ] && continue
    # skip if snap complete
    rl="$RLBASE/runlist_snap${sp}.npy"
    [ -f "$rl" ] || continue
    total=$($PY -c "import numpy as np; print(len(np.load('$rl')))" 2>/dev/null)
    done=$($PY -c "
import glob
s=set()
for f in glob.glob('$DLOG/done_snap${sp}_*.tsv'):
    try:
        with open(f) as fh:
            next(fh)
            for ln in fh:
                try: s.add(int(ln.split('\t',1)[0]))
                except: pass
    except: pass
print(len(s))" 2>/dev/null)
    [ -z "$done" ] && continue
    remain=$(( total - done ))
    [ "$remain" -le 1000 ] && continue   # essentially done

    active=$(squeue -u $U -h -r --name=ps${snap} 2>/dev/null | wc -l)
    if [ "$active" -lt "$MIN_PER_SNAP" ] && [ "$TOTAL" -lt "$MAX_TOTAL" ]; then
        room=$(( MAX_TOTAL - TOTAL ))
        n=$(( ADD_TASKS < room ? ADD_TASKS : room ))
        [ "$n" -lt 1 ] && continue
        # snap131 needs extra RAM: 275M FoF groups OOM-kills at default 24GB
        MEM_OVERRIDE=""
        [ "$snap" -eq 131 ] && MEM_OVERRIDE="--mem-per-cpu=3000"
        sbatch --job-name=ps${snap} $MEM_OVERRIDE \
            --export=ALL,SNAP=${snap},DTM=both,NUM_TASKS_TOTAL=50,COLT_EXE=${COLT_EXE} \
            --array=0-$((n-1)) pipeline_halo.slurm >/dev/null 2>&1
        echo "$(ts) snap${snap}: active=$active remain=$remain -> +$n tasks" >> "$LOG"
        TOTAL=$(( TOTAL + n ))
    fi
done
echo "$(ts) cycle done, total_queue=$TOTAL" >> "$LOG"
