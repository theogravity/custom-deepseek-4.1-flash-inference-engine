#!/bin/bash
# Repeated cold six-client 404k coding primes on a trace image until a GPU fault.
# args: <arm:label>... (arm -> /tmp/ds4-trace-<arm>-compose.yml; override with COMPOSE=/path)
set -o pipefail
R=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
OUT=${OUT:-$R/benchmarks/results/agents/release-trace-core-20261205}
mkdir -p $OUT
ENV_FILE=$HOME/llm/models/.env
k=$(grep -E '^LITELLM_MASTER_KEY=' $ENV_FILE | head -1 | cut -d= -f2-)
export LITELLM_MASTER_KEY="$k" DSV41_API_KEY="$k" API_KEY="$k"
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
c=ds4-trace-test
snapmaps() { docker exec $c sh -c 'for p in /proc/[0-9]*; do grep -q ds4-flash-rs $p/comm 2>/dev/null && cat $p/maps; done' > "$1" 2>/dev/null; }
for spec in "$@"; do
  arm=${spec%%:*}; label=${spec##*:}; compose=${COMPOSE:-/tmp/ds4-trace-$arm-compose.yml}
  rm -rf /tmp/ds4-prefix-trace; mkdir -p /tmp/ds4-prefix-trace; chmod 777 /tmp/ds4-prefix-trace
  before=$(xid)
  echo "$(date +%T) attempt label=$label arm=$arm compose=$compose xid_before=$before" | tee -a $OUT/summary.log
  docker compose --env-file $ENV_FILE -f $compose up --no-build -d >/dev/null 2>&1 || { echo "compose up failed" | tee -a $OUT/summary.log; exit 1; }
  for i in $(seq 1 400); do
    docker logs $c 2>&1 | grep -q '^serving' && break
    docker ps -q -f name=$c | grep -q . || { echo "server exited during boot" | tee -a $OUT/summary.log; docker logs $c > $OUT/$label.server.log 2>&1; exit 1; }
    sleep 5
  done
  sleep 3
  (while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done > $OUT/$label.vram) & sampler=$!
  (sleep 30; snapmaps $OUT/$label.maps30) & snap30=$!
  (sleep 165; snapmaps $OUT/$label.maps) & snap=$!
  t0=$(date +%s.%N); echo "$(date +%T.%N) prime start" > $OUT/$label.timing
  (cd $R/tools && python3 six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 > $OUT/$label-coding404k.jsonl 2> $OUT/$label-coding404k.err); client_rc=$?
  echo "$(date +%T.%N) prime end wall=$(echo "$(date +%s.%N) - $t0" | bc)" >> $OUT/$label.timing
  wait $snap30 $snap 2>/dev/null
  kill $sampler 2>/dev/null
  sleep 5
  docker logs $c > $OUT/$label.server.log 2>&1
  docker compose --env-file $ENV_FILE -f $compose down --timeout 240 >/dev/null 2>&1
  ls -la /tmp/ds4-prefix-trace >> $OUT/$label.prefixls 2>&1; for f in /tmp/ds4-prefix-trace/core.*; do [ -e "$f" ] && cp -a "$f" $OUT/$label.$(basename $f); done
  after=$(xid)
  journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((after-before)) > $OUT/$label.xid 2>/dev/null
  prime=$(grep -o '"seconds": [0-9.]*' $OUT/$label-coding404k.jsonl | head -1 | cut -d' ' -f2)
  dumped=$(grep -c '^release-trace dump:' $OUT/$label.server.log)
  echo "$(date +%T) $label prime=${prime:-none}s client_rc=$client_rc new_xids=$((after-before)) trace_dump=$dumped" | tee -a $OUT/summary.log
  if [ $((after-before)) -gt 0 ] || [ $client_rc -ne 0 ]; then ncore=$(ls $OUT/$label.core.* 2>/dev/null | wc -l); echo "fault or client error: cores=$ncore"  | tee -a $OUT/summary.log; [ $ncore -gt 0 ] && break; echo "fault without core: stopping" | tee -a $OUT/summary.log; break; fi
done
echo "$(date +%T) trace loop done" | tee -a $OUT/summary.log
