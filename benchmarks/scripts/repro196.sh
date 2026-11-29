#!/bin/bash
# usage: repro196.sh <label> <runs> <image> [ENV=VAL...]: fresh start + one cold ~196k request per run; counts Xid faults
label=$1; runs=$2; image=$3; shift 3
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
for kv in "$@"; do export "$kv"; done
export DS4_TP2_IMAGE=$image $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env) DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml ${OVERRIDE--f /tmp/c46/override.yml}"
faults=0; clean=0
for i in $(seq 1 $runs); do
  { docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true
  $C down --timeout 240 >/dev/null 2>&1; $C up --no-build -d --wait >/dev/null 2>&1
  before=$(journalctl -k 2>/dev/null | grep -ci "xid")
  s=$(( (RANDOM<<15) + RANDOM ))
  if python3 tools/cold_prefill.py --timing-only 62000,$s > /tmp/c46/$label-$i.jsonl 2>/dev/null; then r=ok; else r=fail; fi
  sleep 1; after=$(journalctl -k 2>/dev/null | grep -ci "xid")
  x=$((after-before)); [ $x -gt 0 ] && faults=$((faults+1)) || clean=$((clean+1))
  echo "$label run=$i request=$r xid_new=$x" >> /tmp/c46/repro.log
done
echo "$label SUMMARY faults=$faults clean=$clean $*" >> /tmp/c46/repro.log
