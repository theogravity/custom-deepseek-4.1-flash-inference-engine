#!/bin/bash
# usage: cold.sh <label> <image> [ENV=VAL...]: fresh server, ~11k warm-up, cold ~16k/60k/196k with fresh seeds
set -uo pipefail
label=$1; image=$2; shift 2
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
for kv in "$@"; do export "$kv"; done
export DS4_TP2_IMAGE=$image
export $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env); export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml ${OVERRIDE--f /tmp/c46/override.yml}"
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true; $C down --timeout 240 >/dev/null 2>&1; $C up --no-build -d --wait >/dev/null
s=$(( (RANDOM<<15) + RANDOM ))
python3 tools/cold_prefill.py --timing-only 3500,$s > /tmp/c46/$label-warm.jsonl
[ "${WARMSERVER:-0}" = 1 ] && python3 tools/edit_scaling.py --clients 6 --waves 2 > /tmp/c46/$label-c6prior.jsonl
python3 tools/cold_prefill.py --timing-only ${CASES:-$( [ "${MULTI16:-0}" = 1 ] && echo "5000,$((s+1)) 5000,$((s+2)) 5000,$((s+3)) 5000,$((s+4))" || echo "5000,$((s+1)) 19000,$((s+2)) 19000,$((s+4)) 62000,$((s+3))")} > /tmp/c46/$label-cold.jsonl
docker logs dsv41-flash-exl3 > /tmp/c46/$label.full.log 2>&1
python3 -c "
import json
for l in open('/tmp/c46/$label-cold.jsonl'): r=json.loads(l); print(r['prompt_tokens'], round(r['ttft_s'],2), r['passed'])"
