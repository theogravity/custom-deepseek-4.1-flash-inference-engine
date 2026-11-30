#!/bin/bash
until grep -qx vfull-finished /tmp/c46/sel.log; do sleep 15; done
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env); export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
log() { echo "post $*  $(date +%T)" >> /tmp/c46/sel.log; }
env -u SHELLOPTS model-cli stop >> /tmp/c46/sel.log 2>&1; sleep 5
env -u SHELLOPTS model-cli switch dsv41-flash-exl3 >> /tmp/c46/sel.log 2>&1
for i in $(seq 1 120); do docker ps --format '{{.Names}} {{.Status}}' | grep -q "dsv41-flash-exl3.*(healthy)" && break; sleep 10; done
until curl -s -m 5 -H "Authorization: Bearer $LITELLM_MASTER_KEY" http://localhost:8001/v1/models | grep -q DeepSeek; do sleep 10; done; sleep 20
log "vllm up again"
L=vllm; s=$(( (RANDOM<<15) + RANDOM ))
python3 tools/cold_prefill.py --no-metrics --timing-only 3500,$s > /tmp/c46/$L-warm.jsonl 2>/tmp/c46/$L.err2
python3 tools/edit_scaling.py --clients 6 --waves 1 > /tmp/c46/$L-c6prior.jsonl 2>>/tmp/c46/$L.err2
python3 tools/cold_prefill.py --no-metrics --timing-only 330,$((s+1)) 660,$((s+2)) 1300,$((s+3)) 2600,$((s+4)) 4000,$((s+5)) 5200,$((s+6)) > /tmp/c46/$L-tails.jsonl 2>>/tmp/c46/$L.err2
python3 tools/edit_scaling.py --clients 6 --waves 2 > /tmp/c46/$L-c6post.jsonl 2>>/tmp/c46/$L.err2
python3 tools/cold_prefill.py --no-metrics --timing-only 10200,$((s+7)) 20400,$((s+8)) 40800,$((s+9)) 62000,$((s+10)) > /tmp/c46/$L-long.jsonl 2>>/tmp/c46/$L.err2
python3 tools/cold_prefill.py --no-metrics --timing-only 5000,$((s+11)) 19000,$((s+12)) 62000,$((s+13)) 160000,$((s+14)) > /tmp/c46/$L-coldttft.jsonl 2>>/tmp/c46/$L.err2
log "vllm probes done"
env -u SHELLOPTS model-cli stop >> /tmp/c46/sel.log 2>&1; sleep 5
cd /tmp/c46
P="DS4_FULL_TAIL_ROWS=24576 DS4_MOE_CACHE_GIB=88"
S="DS4_RECIPE_PREFILL=1 DS4_COLD_PLAN=/plans/cold-local.json DS4_COLD_PROMPT=1 DS4_HOT_PIN=1 DS4_FULL_TAIL_ROWS=524288 DS4_MOE_CACHE_GIB=80"
for arm in ctrl18d ctrlS; do
  case $arm in ctrl18d) IMG=ds4-flash-rs:tp2-round18d-20261129; E=$P;; *) IMG=ds4-flash-rs:tp2-round19-20261129; E=$S;; esac
  echo "== $arm start $(date +%T) (default prefix dir, GPU base state)" >> /tmp/c46/sel.log
  env -u SHELLOPTS bash /tmp/c46/run.sh $arm $IMG $E >> /tmp/c46/sel.log 2>&1 || echo "$arm FAILED" >> /tmp/c46/sel.log
  python3 /tmp/c46/summ.py /tmp/c46/$arm-c4.jsonl /tmp/c46/$arm-c6.jsonl 2>&1 | tail -3 | sed "s/^/$arm: /" >> /tmp/c46/sel.log
done
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f /tmp/c46/override.yml down --timeout 240 >/dev/null 2>&1
env -u SHELLOPTS model-cli switch dsv41-flash-rust >> /tmp/c46/sel.log 2>&1
echo post-finished >> /tmp/c46/sel.log
