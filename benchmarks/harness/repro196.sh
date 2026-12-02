#!/bin/bash
# repro196.sh <label> <runs> [ENV=VAL...]
# Stability gate: <runs> fresh servers, one cold ~196k prompt each; counts GPU faults (Xids).
source "$(dirname "$0")/lib.sh"
label=$1; runs=$2; shift 2
faults=0
for i in $(seq 1 "$runs"); do
    before=$(xid_count)
    server_up "$@" || { echo "$label run=$i boot failed" | tee -a "$OUT/summary.log"; continue; }
    s=$(( (RANDOM<<15) + RANDOM ))
    if python3 "$REPO/tools/cold_prefill.py" --timing-only 62000,$s > "$OUT/$label-$i.jsonl" 2>/dev/null; then r=ok; else r=fail; fi
    sleep 1; after=$(xid_count); x=$((after-before)); [ $x -gt 0 ] && faults=$((faults+1))
    echo "$label run=$i request=$r xids=$x ttft=$(grep -o '"ttft_s": [0-9.]*' "$OUT/$label-$i.jsonl" | cut -d' ' -f2)" | tee -a "$OUT/summary.log"
    save_log "$label-$i"; server_down
done
echo "$label faults=$faults of $runs" | tee -a "$OUT/summary.log"
