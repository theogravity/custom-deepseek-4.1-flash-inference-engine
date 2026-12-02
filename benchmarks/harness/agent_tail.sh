#!/bin/bash
# agent_tail.sh <label> [ENV=VAL...]
# Agent turn after a busy wave: a 11k warm-up prompt, one 6-client code-edit wave, then fresh tails
# of ~1k/2k/4k/8k/12k/16k new tokens (time to first token each), then two more 6-client waves
# (decode after the tails). SERVER=external for another server.
source "$(dirname "$0")/lib.sh"
label=$1; shift
NOMETRICS=$([ "${SERVER:-}" = external ] && echo --no-metrics)
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else server_up "$@" || exit 1; fi
s=${SEED:-$(( (RANDOM<<15) + RANDOM ))}
python3 "$REPO/tools/cold_prefill.py" $NOMETRICS --timing-only 3500,$s > "$OUT/$label-warm.jsonl" 2>&1
python3 "$REPO/tools/edit_scaling.py" --clients 6 --waves 1 > "$OUT/$label-c6prior.jsonl" 2>&1
python3 "$REPO/tools/cold_prefill.py" $NOMETRICS --timing-only 330,$((s+1)) 660,$((s+2)) 1300,$((s+3)) \
    2600,$((s+4)) 4000,$((s+5)) 5200,$((s+6)) > "$OUT/$label-tails.jsonl" 2> "$OUT/$label-tails.err"
python3 "$REPO/tools/edit_scaling.py" --clients 6 --waves 2 > "$OUT/$label-c6post.jsonl" 2>&1
[ "${SERVER:-}" = external ] || { save_log "$label"; [ -n "${KEEP:-}" ] || server_down; }
python3 - "$OUT/$label-tails.jsonl" "$OUT/$label-c6post.jsonl" "$label" <<'PY' | tee -a "$OUT/summary.log"
import json, sys
tails = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
waves = [json.loads(l) for l in open(sys.argv[2]) if l.startswith("{")]
rows = waves[-1]["rows"] if waves else []
c6 = sum(r["usage"]["completion_tokens"] for r in rows) / max(r["end_s"] for r in rows) if rows else 0
print(sys.argv[3], "tails", " ".join(f"{t['prompt_tokens']}:{t['ttft_s']:.2f}s" for t in tails if "ttft_s" in t),
      f"c6 after {c6:.0f} tok/s")
PY
