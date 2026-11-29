#!/bin/bash
# usage: run.sh <label> <image> [ENV=VAL ...]   -> C4 then C6, 7 waves each
set -euo pipefail
trap 'docker logs dsv41-flash-exl3 > /tmp/c46/$label.fail.log 2>&1' ERR
label=$1; image=$2; shift 2
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
for kv in "$@"; do export "$kv"; done
export DS4_TP2_IMAGE=$image
export $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env)
export DSV41_API_KEY=$LITELLM_MASTER_KEY
export DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml ${OVERRIDE--f /tmp/c46/override.yml}"
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true; $C down --timeout 240 >/dev/null 2>&1 || true
$C up --no-build -d --wait >/dev/null
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader | tr '\n' ' '; echo
(while true; do nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' '; echo; sleep 2; done) > /tmp/c46/$label.vram &
sampler=$!
for c in ${CLIENTS:-4 6}; do
  python3 tools/edit_scaling.py --clients $c --waves 7 > /tmp/c46/$label-c$c.jsonl
done
kill $sampler || true
docker logs dsv41-flash-exl3 2>&1 | grep -E "step-timing|error|panic" | tail -40 > /tmp/c46/$label.log || true
