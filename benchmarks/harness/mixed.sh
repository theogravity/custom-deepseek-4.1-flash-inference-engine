#!/bin/bash
# mixed.sh <label> [ENV=VAL...]
# The mixed long-context sequence that exposed state-dependent regressions and the Xid 31 race:
# fresh server, three waves of 6 x ~100k decode, then 6 x ~400k prompts and one decode wave.
# Output: $OUT/<label>-100k.jsonl, <label>-400k.jsonl, summary line with Xid delta.
source "$(dirname "$0")/lib.sh"
label=$1; shift
before=$(xid_count)
server_up "$@" || exit 1
s=${SEED:-$(( (RANDOM<<15) + RANDOM ))}
python3 "$REPO/tools/long_ctx_decode.py" --seed $s --words 32000 --waves 3 > "$OUT/$label-100k.jsonl" 2> "$OUT/$label.err"
python3 "$REPO/tools/long_ctx_decode.py" --seed $((s+50)) --words 127000 --waves 1 > "$OUT/$label-400k.jsonl" 2>> "$OUT/$label.err"
after=$(xid_count)
save_log "$label"; [ -n "${KEEP:-}" ] || server_down
echo "$label 100k=$(grep -o '"aggregate_tok_s": [0-9.]*' "$OUT/$label-100k.jsonl" | cut -d' ' -f2 | tr '\n' ' ')" \
     "400k=$(grep -o '"aggregate_tok_s": [0-9.]*' "$OUT/$label-400k.jsonl" | cut -d' ' -f2 | tr '\n' ' ')" \
     "request_errors=$(grep -c RuntimeError "$OUT/$label.err")" "xids=$((after-before))" | tee -a "$OUT/summary.log"
