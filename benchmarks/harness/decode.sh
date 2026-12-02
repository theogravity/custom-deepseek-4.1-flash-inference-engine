#!/bin/bash
# decode.sh <label> [ENV=VAL...]
# Agentic code-edit decode: fresh server, tools/edit_scaling.py waves per client count.
#   CLIENTS="1 4 6"  WAVES=5 (first wave is warm-up)  VARY=7 (distinct completions per wave)
#   PRE="<tokens>,<seed>"  optional fresh prompt before decoding (tools/cold_prefill.py)
#   SERVER=external  use an already-running server on :8001 (e.g. the vLLM baseline)
# Output: $OUT/<label>-c<N>.jsonl; summary via analysis/summarize_decode.py
source "$(dirname "$0")/lib.sh"
label=$1; shift
NOMETRICS=$([ "${SERVER:-}" = external ] && echo --no-metrics)   # other servers (vLLM) have no engine counters
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else server_up "$@" || exit 1; fi
vram_sampler "$OUT/$label.vram" & sampler=$!
[ -n "${PRE:-}" ] && python3 "$REPO/tools/cold_prefill.py" $NOMETRICS --timing-only $PRE > "$OUT/$label.pre" 2>&1
for c in ${CLIENTS:-4 6}; do
    python3 "$REPO/tools/edit_scaling.py" --clients "$c" --waves "${WAVES:-5}" ${VARY:+--vary $VARY} > "$OUT/$label-c$c.jsonl"
done
kill $sampler 2>/dev/null
[ "${SERVER:-}" = external ] || { save_log "$label"; [ -n "${KEEP:-}" ] || server_down; }
python3 "$(dirname "$0")/analysis/summarize_decode.py" "$OUT"/$label-c*.jsonl
