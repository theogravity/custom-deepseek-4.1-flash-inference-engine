# reproduce the 16.4k-after-decode fault: fresh server, 11k warm-up, one C6 wave, 12.6k then 16.4k prompt
until grep -q "already running\|Started\|healthy\|Starting" /tmp/c46/switch15b.log 2>/dev/null; do sleep 10; done; sleep 60
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_PREFILL_SAMPLED_TOPK=1 DS4_EXPERT_PREAD=1 DS4_HOST_PAGE_POLICY=cold DS4_RANK_RECLAIM=0 DS4_TP2_ASYNC_PEER=1 DS4_GPU_SLOT_TABLE=1 DS4_GPU_DISPATCH=1 DS4_FULL_TAIL_ROWS=0 DS4_TP2_IMAGE=ds4-flash-rs:tp2-round15-20261129 $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env) DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f /tmp/c46/override.yml"
for arm in sff1-1 sff0-1 sff1-2 sff0-2 sff1-3 sff0-3; do
  export DS4_TP2_SHARD_FROM_FULL=${arm:3:1}
  { docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true; $C down --timeout 240 >/dev/null 2>&1; $C up --no-build -d --wait >/dev/null
  before=$(journalctl -k 2>/dev/null | grep -ci xid)
  s=$(( (RANDOM<<15) + RANDOM ))
  python3 tools/cold_prefill.py --timing-only 3500,$s > /tmp/c46/rep16-$arm-warm.jsonl 2>&1
  python3 tools/edit_scaling.py --clients 6 --waves 1 > /tmp/c46/rep16-$arm-c6.jsonl 2>/dev/null
  python3 tools/cold_prefill.py --timing-only 4000,$((s+1)) 5200,$((s+2)) > /tmp/c46/rep16-$arm.jsonl 2>/tmp/c46/rep16-$arm.err
  docker logs dsv41-flash-exl3 > /tmp/c46/rep16-$arm.full.log 2>&1
  after=$(journalctl -k 2>/dev/null | grep -ci xid)
  echo "rep16 $arm shard_from_full=$DS4_TP2_SHARD_FROM_FULL ok=$(grep -c . /tmp/c46/rep16-$arm.jsonl) err=$(grep -c Error /tmp/c46/rep16-$arm.err) xid_new=$((after-before)) $(python3 -c "
import json
print(' '.join(f\"{json.loads(l)['prompt_tokens']}:{json.loads(l)['ttft_s']:.2f}\" for l in open('/tmp/c46/rep16-$arm.jsonl')))" 2>/dev/null)" >> /tmp/c46/sel.log
done
$C down --timeout 240 >/dev/null 2>&1
env -u SHELLOPTS model-cli switch dsv41-flash-rust >> /tmp/c46/sel.log 2>&1
echo rep16-finished >> /tmp/c46/sel.log
