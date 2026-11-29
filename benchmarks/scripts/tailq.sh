# tailq.sh <label> <image> [ENV..]: fresh server, 11k warm-up, one C6 wave, then fresh tails 1k/2k/4k/8k/12k (TTFT)
label=$1; image=$2; shift 2
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
for kv in "$@"; do export "$kv"; done
export DS4_TP2_IMAGE=$image $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env) DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f /tmp/c46/override.yml"
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true; $C down --timeout 240 >/dev/null 2>&1; $C up --no-build -d --wait >/dev/null
s=$(( (RANDOM<<15) + RANDOM ))
python3 tools/cold_prefill.py --timing-only 3500,$s > /tmp/c46/$label-warm.jsonl
python3 tools/edit_scaling.py --clients 6 --waves 1 > /tmp/c46/$label-c6prior.jsonl
python3 tools/cold_prefill.py --timing-only 330,$((s+1)) 660,$((s+2)) 1300,$((s+3)) 2600,$((s+4)) 4000,$((s+5)) 5200,$((s+6)) > /tmp/c46/$label-tails.jsonl
python3 tools/edit_scaling.py --clients 6 --waves 2 > /tmp/c46/$label-c6post.jsonl 2>/dev/null
docker logs dsv41-flash-exl3 > /tmp/c46/$label.full.log 2>&1
echo "$label $(python3 -c "
import json
print(' '.join(f\"{json.loads(l)['prompt_tokens']}:{json.loads(l)['ttft_s']:.2f}\" for l in open('/tmp/c46/$label-tails.jsonl')))") c6post=$(python3 -c "
import json
w=[json.loads(l) for l in open('/tmp/c46/$label-c6post.jsonl')]
r=w[-1]['rows']; print(round(sum(x['usage']['completion_tokens'] for x in r)/max(x['end_s'] for x in r)))" 2>/dev/null)" >> /tmp/c46/sel.log
