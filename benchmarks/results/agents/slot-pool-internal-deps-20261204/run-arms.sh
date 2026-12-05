#!/bin/bash
# Isolated cold 6x400k + decode-after protocol per arm (same as the 2026-12-04 v8/latest runs).
set -o pipefail
R=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
OUT=$R/benchmarks/results/agents/slot-pool-internal-deps-20261204
ENV_FILE=$HOME/llm/models/.env
k=$(grep -E '^LITELLM_MASTER_KEY=' $ENV_FILE | head -1 | cut -d= -f2-)
export LITELLM_MASTER_KEY="$k" DSV41_API_KEY="$k" API_KEY="$k"
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
run_arm() {
  local arm=$1 label=$2 c=ds4-pooldeps-$1-test
  local before; before=$(xid)
  echo "$(date +%T) arm=$arm label=$label image=$(grep -m1 'image:' /tmp/ds4-pooldeps-$arm-compose.yml | awk '{print $2}') xid_before=$before" | tee -a $OUT/summary.log
  docker compose --env-file $ENV_FILE -f /tmp/ds4-pooldeps-$arm-compose.yml up --no-build -d || { echo "compose up failed" | tee -a $OUT/summary.log; return 1; }
  local i; for i in $(seq 1 400); do
    docker logs $c 2>&1 | grep -q '^serving' && break
    docker ps -q -f name=$c | grep -q . || { echo "server exited during boot" | tee -a $OUT/summary.log; docker logs $c > $OUT/$label.server.log 2>&1; return 1; }
    sleep 5
  done
  sleep 3
  (while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done > $OUT/$label.vram) & local sampler=$!
  (cd $R/tools && python3 six_streams.py --seed 9061204 --input 400000 --output 800 --rounds 2 > $OUT/$label-cold400k.jsonl 2> $OUT/$label-cold400k.err)
  (cd $R/tools && python3 six_streams.py --seed 9061204 --output 256 --rounds 7 > $OUT/$label-decode.jsonl 2> $OUT/$label-decode.err)
  kill $sampler 2>/dev/null
  docker logs $c > $OUT/$label.server.log 2>&1
  docker compose --env-file $ENV_FILE -f /tmp/ds4-pooldeps-$arm-compose.yml down --timeout 240 >/dev/null 2>&1
  local after; after=$(xid)
  python3 - "$OUT/$label" "$((after-before))" <<'EOF' | tee -a $OUT/summary.log
import json,sys
p,x=sys.argv[1],sys.argv[2]
def rounds(f):
    out=[]
    for line in open(f):
        d=json.loads(line)
        out.append(dict(r=d['round'],s=round(d['seconds'],2),tok_s=round(d['aggregate_decode_tok_s'],1),valid=d['all_valid'],conc=d['concurrent'],reused=d['metrics_after']['prefix_reused_tokens']-d['metrics_before']['prefix_reused_tokens']))
    return out
print(p.split('/')[-1],'cold400k',rounds(p+'-cold400k.jsonl'),'decode',rounds(p+'-decode.jsonl'),'new_xids',x)
EOF
}
for spec in "$@"; do run_arm ${spec%%:*} ${spec##*:}; done
echo "$(date +%T) all arms done" | tee -a $OUT/summary.log
