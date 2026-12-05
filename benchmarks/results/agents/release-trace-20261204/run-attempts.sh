#!/bin/bash
# Repeated cold six-client 400k primes on the release-trace image until a GPU fault; args: <arm:label>... (arm = prod|hr512)
set -o pipefail
R=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
OUT=$R/benchmarks/results/agents/release-trace-20261204
ENV_FILE=$HOME/llm/models/.env
k=$(grep -E '^LITELLM_MASTER_KEY=' $ENV_FILE | head -1 | cut -d= -f2-)
export LITELLM_MASTER_KEY="$k" DSV41_API_KEY="$k" API_KEY="$k"
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
c=ds4-trace-test
for spec in "$@"; do
  arm=${spec%%:*}; label=${spec##*:}; compose=/tmp/ds4-trace-$arm-compose.yml
  rm -rf /tmp/ds4-prefix-trace; mkdir -p /tmp/ds4-prefix-trace
  before=$(xid)
  echo "$(date +%T) attempt label=$label arm=$arm xid_before=$before" | tee -a $OUT/summary.log
  docker compose --env-file $ENV_FILE -f $compose up --no-build -d >/dev/null 2>&1 || { echo "compose up failed" | tee -a $OUT/summary.log; exit 1; }
  for i in $(seq 1 400); do
    docker logs $c 2>&1 | grep -q '^serving' && break
    docker ps -q -f name=$c | grep -q . || { echo "server exited during boot" | tee -a $OUT/summary.log; docker logs $c > $OUT/$label.server.log 2>&1; exit 1; }
    sleep 5
  done
  sleep 3
  (while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done > $OUT/$label.vram) & sampler=$!
  (sleep 165; docker exec $c sh -c 'for p in /proc/[0-9]*; do grep -q ds4-flash-rs $p/comm 2>/dev/null && cat $p/maps; done' > $OUT/$label.maps 2>/dev/null) & snap=$!
  (cd $R/tools && python3 six_streams.py --seed 9061204 --input 400000 --output 800 --rounds 1 > $OUT/$label-cold400k.jsonl 2> $OUT/$label-cold400k.err); client_rc=$?
  wait $snap 2>/dev/null
  kill $sampler 2>/dev/null
  sleep 5
  docker logs $c > $OUT/$label.server.log 2>&1
  docker compose --env-file $ENV_FILE -f $compose down --timeout 240 >/dev/null 2>&1
  after=$(xid)
  journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((after-before)) > $OUT/$label.xid 2>/dev/null
  prime=$(grep -o '"seconds": [0-9.]*' $OUT/$label-cold400k.jsonl | head -1 | cut -d' ' -f2)
  dumped=$(grep -c '^release-trace dump:' $OUT/$label.server.log)
  echo "$(date +%T) $label prime=${prime:-none}s client_rc=$client_rc new_xids=$((after-before)) trace_dump=$dumped" | tee -a $OUT/summary.log
  if [ $((after-before)) -gt 0 ] || [ $client_rc -ne 0 ]; then echo "fault or client error: stopping" | tee -a $OUT/summary.log; break; fi
done
echo "$(date +%T) trace loop done" | tee -a $OUT/summary.log
