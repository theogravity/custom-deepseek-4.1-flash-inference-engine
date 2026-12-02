#!/bin/bash
# long_ctx.sh <label> [ENV=VAL...]
# Concurrent long-context decode: N distinct random-code contexts are primed (prompt fill), then
# waves of N concurrent ~800-token essays (tools/long_ctx_decode.py).
#   WORDS=127000 (~400k tokens; 32000 ~ 100k)  CLIENTS=6  WAVES=2  SEED=4242
#   SAMPLE=1   also generate two short essays first (fills the expert cache with prose experts;
#              with WORDS=32000 this is the "essay -> 6 x 100k" out-of-memory check)
#   SERVER=external  use an already-running server on :8001
# Output: $OUT/<label>.jsonl (prime seconds, per-wave aggregate tok/s), <label>.err, Xid delta.
source "$(dirname "$0")/lib.sh"
label=$1; shift
before=$(xid_count)
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else server_up "$@" || exit 1; fi
if [ -n "${SAMPLE:-}" ]; then
python3 - > "$OUT/$label.sample" 2>&1 <<'PY'
import json, os, time
from urllib.request import Request, urlopen
key = os.environ["API_KEY"]
for topic in ["the history of the printing press", "how a garbage collector works"]:
    body = {"model": "DeepSeek V4.1 Flash", "messages": [{"role": "user", "content": f"Write a short essay (about 250 words) on {topic}."}], "max_tokens": 600, "temperature": 0}
    t = time.time()
    out = json.load(urlopen(Request("http://127.0.0.1:8001/v1/chat/completions", json.dumps(body).encode(), {"Authorization": "Bearer " + key, "Content-Type": "application/json"}), timeout=600))
    print(json.dumps(dict(s=round(time.time() - t, 1), usage=out.get("usage"), text=out["choices"][0]["message"].get("content"))))
PY
fi
python3 "$REPO/tools/long_ctx_decode.py" --seed "${SEED:-4242}" --clients "${CLIENTS:-6}" --words "${WORDS:-127000}" \
    --waves "${WAVES:-2}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
after=$(xid_count)
[ "${SERVER:-}" = external ] || { save_log "$label"; [ -n "${KEEP:-}" ] || server_down; }
echo "$label prime=$(grep -o '"seconds": [0-9.]*' "$OUT/$label.jsonl" | head -1 | cut -d' ' -f2)s" \
     "decode=$(grep -o '"aggregate_tok_s": [0-9.]*' "$OUT/$label.jsonl" | cut -d' ' -f2 | tr '\n' ' ')" \
     "request_errors=$(grep -c RuntimeError "$OUT/$label.err")" "xids=$((after-before))" | tee -a "$OUT/summary.log"
