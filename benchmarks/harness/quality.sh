#!/bin/bash
# quality.sh <label> [ENV=VAL...]
# Output-quality checks on one server: GSM8K-200 + HumanEval-164 (needs the sandboxed probe from
# the vLLM recipe workspace, see QUALITY_PROBE below) and needle retrieval at ~100k and ~400k.
#   QUALITY_PROBE  path to quality_probe_sandboxed.py (default ~/llm/patches/dsv41-bench/...);
#                  skipped when missing. EVALDATA / SANDBOX_IMAGE as that probe expects.
#   SERVER=external  use an already-running server on :8001
source "$(dirname "$0")/lib.sh"
label=$1; shift
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else server_up "$@" || exit 1; fi
probe="${QUALITY_PROBE:-$HOME/llm/patches/dsv41-bench/quality_probe_sandboxed.py}"
if [ -f "$probe" ]; then
    PORT=8001 SERVED_MODEL="DeepSeek V4.1 Flash" EVALDATA="${EVALDATA:-$HOME/dsv41-evaldata}" \
    SANDBOX_IMAGE="${SANDBOX_IMAGE:-dsv41-flash-1017-exl3-3bpw-sm120-lmcache:latest}" OUT="$OUT/$label-quality.jsonl" \
        python3 "$probe" > "$OUT/$label-quality.txt" 2>&1
    grep -E "GSM8K|HumanEval" "$OUT/$label-quality.txt" | tee -a "$OUT/summary.log"
else
    echo "$label: quality probe not found at $probe (skipped)" | tee -a "$OUT/summary.log"
fi
# Needles: a 400-token answer budget can end inside the reasoning (empty answer); the gate reruns
# misses with a 2,000-token budget to tell budget from retrieval.
python3 "$REPO/tools/needles.py" --seed 3901 --words 32000 > "$OUT/$label-needles-100k.jsonl" 2>&1
python3 "$REPO/tools/needles.py" --seed 4102 --words 127000 > "$OUT/$label-needles-400k.jsonl" 2>&1
python3 "$REPO/tools/needles.py" --seed 3901 --words 32000 --max-tokens 2000 > "$OUT/$label-needles-100k-2k.jsonl" 2>&1
for f in 100k 400k 100k-2k; do echo "$label needles $f: $(grep summary "$OUT/$label-needles-$f.jsonl")" | tee -a "$OUT/summary.log"; done
[ "${SERVER:-}" = external ] || { save_log "$label-quality"; server_down; }
