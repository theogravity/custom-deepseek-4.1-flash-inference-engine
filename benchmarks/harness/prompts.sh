#!/bin/bash
# prompts.sh <label> [ENV=VAL...]
# Cold single-request prompt timing (time to first token) on a warm server: a 5k warm-up prompt,
# then PROMPTS (default ~60k and ~196k tokens; e.g. PROMPTS="160000,<seed>" for ~505k).
# Each PROMPTS item is <words>,<seed>; ~3.16 tokens per word. SERVER=external for another server.
source "$(dirname "$0")/lib.sh"
label=$1; shift
NOMETRICS=$([ "${SERVER:-}" = external ] && echo --no-metrics)   # other servers (vLLM) have no engine counters
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else server_up "$@" || exit 1; fi
s=${SEED:-$(( (RANDOM<<15) + RANDOM ))}
python3 "$REPO/tools/cold_prefill.py" $NOMETRICS --timing-only 5000,$((s+7)) > "$OUT/$label.warm" 2>&1
python3 "$REPO/tools/cold_prefill.py" $NOMETRICS --timing-only ${PROMPTS:-19000,$s 62000,$((s+1))} > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
[ "${SERVER:-}" = external ] || { save_log "$label"; [ -n "${KEEP:-}" ] || server_down; }
python3 - "$OUT/$label.jsonl" <<'PY' | tee -a "$OUT/summary.log"
import json, sys
for line in open(sys.argv[1]):
    if line.startswith("{"):
        d = json.loads(line)
        if "ttft_s" in d:
            n = d.get("prompt_tokens", 0)
            print(f"prompt {n} tokens: ttft {d['ttft_s']:.2f} s, {n / d['ttft_s']:.0f} tok/s")
PY
