#!/bin/bash
# usage: pt.sh <label> <image> [ENV=VAL...]: static layout, fresh boot, 60k + 196k prompts with phase timing
L=$1; IMG=$2; shift 2; for kv in "$@"; do export "$kv"; done
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_PREFILL_SAMPLED_TOPK=1 DS4_EXPERT_PREAD=1 DS4_TP2_SHARD_FROM_FULL=1 DS4_HOST_PAGE_POLICY=cold DS4_RANK_RECLAIM=0 DS4_TP2_ASYNC_PEER=1 DS4_GPU_SLOT_TABLE=1 DS4_GPU_DISPATCH=1 DS4_GPU_ROUTER=1 DS4_HOST_PREFIX_DIR=/tmp/c46/prefix-scratch DS4_TP2_IMAGE=$IMG $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env) DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY DS4_PREFILL_TIMING=1 DS4_RECIPE_PREFILL=1 DS4_COLD_PLAN=/plans/cold-local.json DS4_COLD_PROMPT=1 DS4_HOT_PIN=1 DS4_FULL_TAIL_ROWS=524288 DS4_MOE_CACHE_GIB=80
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f /tmp/c46/override.yml"
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true; $C down --timeout 240 >/dev/null 2>&1
rm -rf /tmp/c46/prefix-scratch/*
$C up --no-build -d >/dev/null 2>&1
until docker logs dsv41-flash-exl3 2>&1 | grep -q "^serving"; do sleep 5; done; sleep 3
s=${SEED:-$(( (RANDOM<<15) + RANDOM ))}
python3 tools/cold_prefill.py --timing-only 19000,$s 62000,$((s+1)) > /tmp/c46/$L.jsonl 2>/tmp/c46/$L.err
docker logs dsv41-flash-exl3 > /tmp/c46/$L.full.log 2>&1
$C down --timeout 240 >/dev/null 2>&1
echo $L-finished >> /tmp/c46/sel.log
