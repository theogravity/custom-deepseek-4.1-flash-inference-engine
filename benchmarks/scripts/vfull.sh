#!/bin/bash
# Full native (round 19) vs vLLM comparison at GPU base state. usage: vfull.sh
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env); export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
log() { echo "vfull $*  $(date +%T)" >> /tmp/c46/sel.log; }
arm() { L=$1
  nvidia-smi --query-gpu=index,power.limit,clocks.max.sm --format=csv,noheader | sed -n 2,3p | tr '\n' ' ' > /tmp/c46/$L-gpu.txt
  echo "cpu_cap_uw=$(cat /sys/class/hwmon/hwmon4/power1_cap)" >> /tmp/c46/$L-gpu.txt
  before=$(journalctl -k 2>/dev/null | grep -ci xid)
  cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
  s=$(( (RANDOM<<15) + RANDOM ))
  python3 tools/cold_prefill.py --timing-only 3500,$s > /tmp/c46/$L-warm.jsonl 2>/tmp/c46/$L.err
  for c in 1 4 6; do python3 tools/edit_scaling.py --clients $c --waves 7 > /tmp/c46/$L-c$c.jsonl 2>>/tmp/c46/$L.err; done
  log "$L edit done"
  cd /home/theo/llm/patches/dsv41-bench; python3 -I decode_bench2.py > /tmp/c46/$L-decode28k.txt 2>&1
  log "$L decode28k done"
  cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
  python3 tools/edit_scaling.py --clients 6 --waves 1 > /tmp/c46/$L-c6prior.jsonl 2>>/tmp/c46/$L.err
  python3 tools/cold_prefill.py --timing-only 330,$((s+1)) 660,$((s+2)) 1300,$((s+3)) 2600,$((s+4)) 4000,$((s+5)) 5200,$((s+6)) > /tmp/c46/$L-tails.jsonl 2>>/tmp/c46/$L.err
  python3 tools/edit_scaling.py --clients 6 --waves 2 > /tmp/c46/$L-c6post.jsonl 2>>/tmp/c46/$L.err
  python3 tools/cold_prefill.py --timing-only 10200,$((s+7)) 20400,$((s+8)) 40800,$((s+9)) 62000,$((s+10)) > /tmp/c46/$L-long.jsonl 2>>/tmp/c46/$L.err
  log "$L tails done"
  cd /home/theo/llm/patches/dsv41-bench
  for w in 5000 19000 62000 160000 414000; do python3 -I long_prefill.py $w $((s+w)) > /tmp/c46/$L-lp-$w.txt 2>&1; done
  log "$L long_prefill done"
  cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
  python3 tools/cold_prefill.py --timing-only 5000,$((s+11)) 19000,$((s+12)) 62000,$((s+13)) 160000,$((s+14)) > /tmp/c46/$L-coldttft.jsonl 2>>/tmp/c46/$L.err
  cd /home/theo/llm/patches/dsv41-bench; python3 -I six400.py $((s+99)) 128000 > /tmp/c46/$L-six400.txt 2>&1
  after=$(journalctl -k 2>/dev/null | grep -ci xid)
  log "$L all done xid_new=$((after-before))"
}
arm n19b
env -u SHELLOPTS model-cli stop >> /tmp/c46/sel.log 2>&1; sleep 5
env -u SHELLOPTS model-cli switch dsv41-flash-exl3 >> /tmp/c46/sel.log 2>&1
for i in $(seq 1 120); do docker ps --format '{{.Names}} {{.Status}}' | grep -q "dsv41-flash-exl3.*(healthy)" && break; sleep 10; done
until curl -s -m 5 -H "Authorization: Bearer $LITELLM_MASTER_KEY" http://localhost:8001/v1/models | grep -q DeepSeek; do sleep 10; done; sleep 20
log "vllm up"
arm vllm
env -u SHELLOPTS model-cli stop >> /tmp/c46/sel.log 2>&1; sleep 5
env -u SHELLOPTS model-cli switch dsv41-flash-rust >> /tmp/c46/sel.log 2>&1
echo vfull-finished >> /tmp/c46/sel.log
