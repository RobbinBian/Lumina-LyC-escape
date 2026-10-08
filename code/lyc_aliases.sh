# =============================================================================
# LyC Pipeline Aliases & Functions
# Add to ~/.bashrc:  source ~/project/LyC/code/lyc_aliases.sh
# =============================================================================

LYC_PIPELINE_DIR="$HOME/project/LyC/code/pipeline"
LYC_LOGS_DIR="$HOME/project/LyC/logs"
LYC_TABLES_DIR="$HOME/project/LyC/tables"
LYC_ICS_DIR="$HOME/orcd/pool/LyC/ics"
LYC_OUTPUT_DIR="$HOME/orcd/pool/LyC/output"
LYC_PARTITIONS="ou_mki,sched_mit_mvogelsb,mit_normal,ou_mki_preempt,mit_preemptable"

# =============================================================================
# Auto-detect latest job ID
# =============================================================================

# Get the latest array job ID (most recently submitted)
_latest_jid() {
    squeue -u $USER -o "%i" -h 2>/dev/null | grep "_" | sed 's/_.*//' | sort -n | tail -1
}

# Usage: jid [job_id]  -- show or list recent job IDs
jid() {
    if [[ -n "$1" ]]; then
        # Show info for specific job
        sacct -j "$1" --format=JobID%20,JobName%20,State%12,Elapsed -n | head -3
    else
        # List recent jobs
        echo "=== Recent Jobs ==="
        sacct -u $USER -S "$(date -d '3 days ago' +%Y-%m-%d 2>/dev/null || date -v-3d +%Y-%m-%d)" \
            --format=JobID%15,JobName%20,State%12,Start%20 -n \
            | grep -v "\.batch" | grep -v "\.extern" | grep -v "_[0-9]" \
            | head -20
    fi
}

# =============================================================================
# Queue & Resource Monitoring
# =============================================================================

alias sq='squeue -u $USER -r -o "%.8T" | sort | uniq -c | grep -v STATE'
alias sqp='squeue -u $USER -r -t RUNNING -o "%P" | sort | uniq -c | grep -v PARTITION'
alias sqn='squeue -u $USER -r -t RUNNING -o "%.10i %.20P %.15N" | sort -k2'
alias sqf='sinfo -p $LYC_PARTITIONS -o "%.25P %.5a %.6D %.6t %.14C"'

# Dashboard: all-in-one
lyc() {
    echo "=== Job Status ==="
    squeue -u $USER -r -o "%.8T" | sort | uniq -c | grep -v STATE
    echo ""
    echo "=== Running by Partition ==="
    squeue -u $USER -r -t RUNNING -o "%P" | sort | uniq -c | grep -v PARTITION
    echo ""
    echo "=== Available Resources ==="
    sinfo -p $LYC_PARTITIONS -o "%.25P %.5a %.6D %.6t %.14C"
}

# =============================================================================
# Job Inspection  (all accept optional job_id, default = latest)
# =============================================================================

# Show all failed tasks
jfail() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Job: $jid"
    sacct -j "$jid" --format=JobID%20,State%12,Elapsed -n \
        | grep -v COMPLETED | grep -v RUNNING | grep -v PENDING \
        | grep -v "\.batch" | grep -v "\.extern"
}

# Failed task IDs (comma-separated, for --array)
jfail-ids() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    sacct -j "$jid" --format=JobID%20,State -n \
        | grep -v COMPLETED | grep -v RUNNING | grep -v PENDING \
        | grep -v "\.batch" | grep -v "\.extern" \
        | awk -F'[_ ]' '{for(i=1;i<=NF;i++) if($i+0==$i && $i!="") print $i}' \
        | sort -n | uniq | paste -sd,
}

# Progress summary
jprog() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Job: $jid"
    local total=$(sacct -j "$jid" --format=JobID -n | grep -c "${jid}_[0-9]")
    local done=$(sacct -j "$jid" --format=JobID%20,State -n | grep -c COMPLETED)
    local run=$(sacct -j "$jid" --format=JobID%20,State -n | grep -c RUNNING)
    local pend=$(sacct -j "$jid" --format=JobID%20,State -n | grep -c PENDING)
    local fail=$((total - done - run - pend))
    echo "Total: ${total}  Done: ${done}  Running: ${run}  Pending: ${pend}  Failed: ${fail}"
}

# Elapsed time of running tasks
jtime() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Job: $jid"
    sacct -j "$jid" --format=JobID%20,State%10,Elapsed%12,NodeList%15 -n \
        | grep RUNNING | grep -v "\.batch" | grep -v "\.extern" | head -20
}

# =============================================================================
# Log Inspection
# =============================================================================

# Usage: jlog [job_id] [task_id]  -- view .out log
jlog() {
    local jid=${1:-$(_latest_jid)}
    local tid=${2:-0}
    local f=$(ls ${LYC_LOGS_DIR}/*_${jid}_${tid}.out 2>/dev/null | head -1)
    if [[ -z "$f" ]]; then echo "Log not found for ${jid}_${tid}"; return 1; fi
    less "$f"
}

# Usage: jerr [job_id] [task_id]  -- tail .err log (progress bars)
jerr() {
    local jid=${1:-$(_latest_jid)}
    local tid=${2:-0}
    local f=$(ls ${LYC_LOGS_DIR}/*_${jid}_${tid}.err 2>/dev/null | head -1)
    if [[ -z "$f" ]]; then echo "Log not found for ${jid}_${tid}"; return 1; fi
    tail -20 "$f"
}

# Usage: jerrors [job_id]  -- find tasks with errors
jerrors() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Job: $jid — tasks with errors:"
    grep -c "error\|Error\|killed\|Traceback" ${LYC_LOGS_DIR}/*_${jid}_*.err 2>/dev/null | grep -v ":0$"
}

# =============================================================================
# Log Management
# =============================================================================

# Usage: logls [pattern]  -- list recent logs (optional grep pattern)
logls() {
    if [[ -n "$1" ]]; then
        ls -lt ${LYC_LOGS_DIR}/*${1}* 2>/dev/null | head -30
    else
        ls -lt ${LYC_LOGS_DIR}/ | head -30
    fi
}

# Usage: logarchive <job_id>  -- move logs for a job into a subdirectory
logarchive() {
    local jid=${1:?"Usage: logarchive <job_id>"}
    local dest="${LYC_LOGS_DIR}/archived/${jid}"
    mkdir -p "$dest"
    mv ${LYC_LOGS_DIR}/*_${jid}_*.{out,err} "$dest/" 2>/dev/null
    echo "Archived $(ls "$dest" | wc -l) files -> $dest"
}

# Usage: logarchive-snap <snap>  -- archive all logs for a snapshot
logarchive-snap() {
    local snap=$(printf '%03d' "${1:?"Usage: logarchive-snap <snap>"}")
    local dest="${LYC_LOGS_DIR}/archived/snap${snap}"
    mkdir -p "$dest"
    mv ${LYC_LOGS_DIR}/*_${snap}_*.{out,err} "$dest/" 2>/dev/null
    # Also move chain/merge/filter logs
    mv ${LYC_LOGS_DIR}/*_${snap}*.{out,err} "$dest/" 2>/dev/null
    echo "Archived to $dest ($(ls "$dest" | wc -l) files)"
}

# Clean logs (with confirmation)
logclean() {
    local count=$(ls ${LYC_LOGS_DIR}/*.{out,err} 2>/dev/null | wc -l)
    echo "$count log files in ${LYC_LOGS_DIR}/"
    read -p "Delete all? [y/N] " confirm
    if [[ "$confirm" == "y" || "$confirm" == "Y" ]]; then
        rm -f ${LYC_LOGS_DIR}/*.out ${LYC_LOGS_DIR}/*.err
        echo "Deleted."
    fi
}

# =============================================================================
# Retry Failed Tasks
# =============================================================================

# Usage: jretry <slurm_script> <snap> [job_id] [num_tasks_override] [time_limit]
# Example: jretry compute_L.slurm 121             # auto-detect job_id & num_tasks
#          jretry compute_L.slurm 121 9989266 498 24:00:00
jretry() {
    local slurm=${1:?"Usage: jretry <slurm_script> <snap> [job_id] [num_tasks_override] [time_limit]"}
    local snap=${2:?"Usage: jretry <slurm_script> <snap> [job_id] [num_tasks_override] [time_limit]"}
    local jid=${3:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    # Auto-detect num_tasks from original job's .out log
    local nto=${4:-$(head -2 ${LYC_LOGS_DIR}/*_${jid}_0.out 2>/dev/null | grep -oP '/ \K[0-9]+' | head -1)}
    [[ -z "$nto" ]] && { echo "Cannot detect NUM_TASKS, please specify manually"; return 1; }
    local tlim=${5:-"24:00:00"}
    local snap_fmt=$(printf '%03d' "$snap")
    local failed_ids
    failed_ids=$(jfail-ids "$jid")
    if [[ -z "$failed_ids" ]]; then
        echo "No failed tasks found for job $jid"
        return 0
    fi
    echo "Job: $jid"
    echo "Failed tasks: $failed_ids"
    echo "Script: $slurm | Snap: $snap | NUM_TASKS_OVERRIDE: $nto | Time: $tlim"
    read -p "Submit? [y/N] " confirm
    if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
        echo "Cancelled."
        return 0
    fi
    sbatch --export=ALL,SNAP="$snap",NUM_TASKS_OVERRIDE="$nto" \
           --array="$failed_ids" \
           --partition="$LYC_PARTITIONS" \
           --time="$tlim" \
           --job-name="${slurm%%.*}_s${snap_fmt}_retry" \
           "${LYC_PIPELINE_DIR}/${slurm}"
}

# =============================================================================
# Data & Results Inspection
# =============================================================================

# Partial result files
jparts() {
    local snap=$(printf '%03d' "${1:?"Usage: jparts <snap>"}")
    echo "=== Partial files for snap ${snap} ==="
    local count=$(ls ${LYC_TABLES_DIR}/runlist_snap${snap}_L_part*.tsv 2>/dev/null | wc -l)
    echo "Partial files: ${count}"
    if [[ $count -gt 0 ]]; then
        local halos=$(cat ${LYC_TABLES_DIR}/runlist_snap${snap}_L_part*.tsv | grep -v "^gid" | wc -l)
        echo "Halos processed: ${halos}"
    fi
    local merged="${LYC_TABLES_DIR}/runlist_snap${snap}_L.tsv"
    if [[ -f "$merged" ]]; then
        local mcount=$(( $(wc -l < "$merged") - 1 ))
        echo "Merged file: ${mcount} halos"
    fi
}

# IC file count
nic() {
    local snap=$(printf '%03d' "${1:?"Usage: nic <snap>"}")
    echo "IC files: $(find ${LYC_ICS_DIR} -name "colt_${snap}_g*.hdf5" | wc -l)"
}

# Output file count
nout() {
    local snap=$(printf '%03d' "${1:?"Usage: nout <snap>"}")
    echo "Output files: $(find ${LYC_OUTPUT_DIR} -name "ion_${snap}_g*.hdf5" 2>/dev/null | wc -l)"
}

# COLT OK/SKIP/FAIL stats
colt-stats() {
    local snap=$(printf '%03d' "${1:?"Usage: colt-stats <snap>"}")
    echo "=== COLT stats for snap ${snap} ==="
    echo "OK:   $(grep -rh "\[OK\]" ${LYC_LOGS_DIR}/colt_*_${snap}_*.out 2>/dev/null | wc -l)"
    echo "SKIP: $(grep -rh "\[SKIP\]" ${LYC_LOGS_DIR}/colt_*_${snap}_*.out 2>/dev/null | wc -l)"
    echo "FAIL: $(grep -rh "\[FAIL\]" ${LYC_LOGS_DIR}/colt_*_${snap}_*.out 2>/dev/null | wc -l)"
}

# Flag distribution for partial results
jflags() {
    local snap=$(printf '%03d' "${1:?"Usage: jflags <snap>"}")
    echo "=== Flag distribution for snap ${snap} ==="
    cut -f6 ${LYC_TABLES_DIR}/runlist_snap${snap}_L_part*.tsv 2>/dev/null \
        | grep -v "^flag$" | sort | uniq -c | sort -rn
}

# Detailed queue status (RUNNING/PENDING breakdown)
jqueue() {
    local jid=${1:-$(_latest_jid)}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Job: $jid"
    squeue -u $USER -j "$jid" -r -o "%.8T" | sort | uniq -c | grep -v STATE
}

# Runlist stats
runlist() {
    local snap=$(printf '%03d' "${1:?"Usage: runlist <snap>"}")
    for f in ${LYC_TABLES_DIR}/runlist_snap${snap}*.tsv; do
        [[ -f "$f" ]] && echo "$(basename $f): $(( $(wc -l < "$f") - 1 )) halos"
    done
}

# =============================================================================
# Build & Deploy
# =============================================================================

colt-build() {
    cd ~/colt || return 1
    source colt_env.sh
    if ! grep -q '^NO_MPI:[[:space:]]*true' defines.yaml; then
        echo "Add 'NO_MPI: true' after MACHINE in ~/colt/defines.yaml before building colt_nompi."
        return 1
    fi
    make clean
    make -j 8 EXE=colt_nompi
}
alias inode='salloc -n 1 -c 8 --mem=16G -t 1:00:00 -p sched_mit_mvogelsb'

# =============================================================================
# Job Management
# =============================================================================

alias jkill='scancel -u $USER'

# Usage: jtimelimit [job_id] <new_time>
jtimelimit() {
    if [[ $# -eq 1 ]]; then
        local jid=$(_latest_jid)
        local tlim=$1
    else
        local jid=$1
        local tlim=$2
    fi
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Updating job $jid -> TimeLimit=$tlim"
    scontrol update JobId="$jid" TimeLimit="$tlim"
}

# Usage: jpartition [job_id] [partitions]
jpartition() {
    local jid=${1:-$(_latest_jid)}
    local parts=${2:-"$LYC_PARTITIONS"}
    [[ -z "$jid" ]] && { echo "No jobs found"; return 1; }
    echo "Updating job $jid -> Partition=$parts"
    scontrol update JobId="$jid" Partition="$parts"
}

# =============================================================================
# Pipeline Shortcuts
# =============================================================================

alias cdp='cd ${LYC_PIPELINE_DIR}'
alias lyc-submit='${LYC_PIPELINE_DIR}/submit_pipeline.sh'

lyc-merge() {
    local snap=${1:?"Usage: lyc-merge <snap>"}
    cd ${LYC_PIPELINE_DIR} && python compute_L.py --snap "$snap" --merge
}
