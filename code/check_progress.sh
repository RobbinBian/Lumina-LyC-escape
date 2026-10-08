#!/bin/bash
# check_colt_efficiency.sh — 快速扫描 COLT .out 日志的关键指标
# Usage: ./check_colt_efficiency.sh [log_dir]
#        ./check_colt_efficiency.sh ~/project/LyC/logs

LOGDIR="${1:-$HOME/project/LyC/logs}"

# Find all .out and .err files (exclude archived/)
FILES=$(find "${LOGDIR}" -path "*/archived" -prune -o \( -name "*.out" -o -name "*.err" \) -print 2>/dev/null)
NFILES=$(echo "$FILES" | grep -c .)

echo "=== COLT Wall Clock Efficiency Summary ==="
echo "Log dir : ${LOGDIR}"
echo "Files   : ${NFILES}"
echo ""

# Extract wall clock efficiency values
EFFDATA=$(grep -rh --exclude-dir=archived "Wall clock efficiency" ${LOGDIR}/*.out ${LOGDIR}/*.err 2>/dev/null \
  | grep -oP '[\d.]+%' | sed 's/%//')

if [ -z "$EFFDATA" ]; then
    echo "[WARN] No 'Wall clock efficiency' lines found. Trying subdirs..."
    EFFDATA=$(grep -rh --exclude-dir=archived "Wall clock efficiency" ${LOGDIR} 2>/dev/null \
      | grep -oP '[\d.]+%' | sed 's/%//')
fi

if [ -z "$EFFDATA" ]; then
    echo "[ERROR] No COLT timing data found in ${LOGDIR}"
    exit 1
fi

echo "$EFFDATA" | sort -n | awk '
  { vals[NR] = $1+0; sum += $1+0 }
  END {
    printf "--- Efficiency ---\n"
    printf "  Count  : %d halos\n", NR
    printf "  Mean   : %.2f%%\n", sum/NR
    printf "  Median : %.2f%%\n", vals[int(NR/2)+1]
    printf "  Min    : %.2f%%\n", vals[1]
    printf "  Max    : %.2f%%\n", vals[NR]
    low=0; for(i=1;i<=NR;i++) if(vals[i]<10) low++
    printf "  < 10%%  : %d / %d (%.0f%%)\n", low, NR, 100*low/NR
  }'

echo ""
echo "--- Total real clock time per halo ---"
grep -rh --exclude-dir=archived "Total real clock time" ${LOGDIR} 2>/dev/null \
  | grep -oP '= [\d.]+ s' | awk '{print $2}' | sort -n | awk '
  { vals[NR]=$1+0; sum+=$1+0 }
  END {
    if(NR==0){print "  No data"; exit}
    printf "  Count  : %d\n", NR
    printf "  Mean   : %.0f s (%.1f min)\n", sum/NR, sum/NR/60
    printf "  Median : %.0f s\n", vals[int(NR/2)+1]
    printf "  Min    : %.0f s\n", vals[1]
    printf "  Max    : %.0f s (%.1f min)\n", vals[NR], vals[NR]/60
  }'

echo ""
echo "--- MCRT calc time ---"
grep -rh --exclude-dir=archived "COLT MCRT calc" ${LOGDIR} 2>/dev/null \
  | grep -oP '= [\d.]+ s' | awk '{print $2}' | sort -n | awk '
  { vals[NR]=$1+0; sum+=$1+0 }
  END {
    if(NR==0){print "  No data"; exit}
    printf "  Count  : %d\n", NR
    printf "  Mean   : %.0f s (%.1f min)\n", sum/NR, sum/NR/60
    printf "  Median : %.0f s\n", vals[int(NR/2)+1]
    printf "  Min    : %.0f s\n", vals[1]
    printf "  Max    : %.0f s (%.1f min)\n", vals[NR], vals[NR]/60
  }'

echo ""
echo "=== Top 5 lowest efficiency (worst) ==="
grep -rHn --exclude-dir=archived "Wall clock efficiency" ${LOGDIR} 2>/dev/null \
  | sed 's/\:.*Wall clock efficiency = */\t/' | sed 's/%.*//' \
  | sort -t$'\t' -k2 -n | head -5 \
  | awk -F'\t' '{ printf "  %6.2f%%  %s\n", $2, $1 }'

echo ""
echo "=== Top 5 highest efficiency (best) ==="
grep -rHn --exclude-dir=archived "Wall clock efficiency" ${LOGDIR} 2>/dev/null \
  | sed 's/\:.*Wall clock efficiency = */\t/' | sed 's/%.*//' \
  | sort -t$'\t' -k2 -rn | head -5 \
  | awk -F'\t' '{ printf "  %6.2f%%  %s\n", $2, $1 }'

echo ""
echo "=== OMP_NUM_THREADS in use ==="
grep -rh --exclude-dir=archived "OMP_NUM_THREADS\|omp_threads\|threads" ${LOGDIR} 2>/dev/null \
  | grep -oP '\d+ (OMP |threads|omp)' | sort | uniq -c | sort -rn | head -5

echo ""
echo "=== Recent errors/failures ==="
grep -rh --exclude-dir=archived "\[FAIL\]\|\[COLT FAIL\]\|FAILED\|Segmentation\|error" ${LOGDIR} 2>/dev/null \
  | tail -10
