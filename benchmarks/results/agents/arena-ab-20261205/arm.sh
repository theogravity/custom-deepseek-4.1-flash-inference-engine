#!/bin/bash
# arm.sh <label> [DS4_IMAGE=img] [ENV=VAL...]   (decode-arena coding A/B/A, 2026-12-05; from alloc-flags-coding-20261205/arm.sh)
# Default image: the arena image. Extra: /metrics snapshots after the prime and after the coding waves.
# One fresh boot of $DS4_IMAGE with production.env + DS4_STEP_TIMING=1 + the arm's ENV=VAL,
# GPU core dumps on (DS4_EXTRA_COMPOSE), empty prefix tier. Cold coding prime (six_streams, seed
# 26611502719397, 404k), long_decode on the vllm-gap A1 histories (6 clients, 768 tokens, 1 warm-up
# + 6 measured waves), then the 25k C6 check (decode.sh CLIENTS=6, SERVER=external) on the same boot.
# Free VRAM every 2 s, native /metrics every 30 s, timestamped server log. On a fault (error 700,
# terminating worker, or a new Xid) any core.* is copied to release-trace-core-20261205/<label>/ and
# the runner writes FAULT-<label>.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/arena-ab-20261205 NO_RESTORE=1
export DS4_EXTRA_COMPOSE="-f /tmp/ds4-arena-ab-core.yml"
label=$1; shift
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:decode-arena-20261205}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
source $REPO/benchmarks/harness/lib.sh
O=$DS4_BENCH_OUT; H=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
CORES=$REPO/benchmarks/results/agents/release-trace-core-20261205/$label
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') args=DS4_STEP_TIMING=1 $*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
env_check() { docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DS4_(RECLAIM|LAZY|POOL_CLASSES|ALLOC_TRACE|STEP_TIMING|TRANSIENT_POOL|MOE_HEADROOM|DECODE_ARENA|FREE_ALL)' | sort >> "$O/$label.meta"; }
save_ts_log() { docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1 || true; }
copy_cores() {
    ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
    local f n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; mkdir -p "$CORES"; cp -a "$f" "$CORES/"; n=$((n+1)); done
    echo "cores_copied=$n" >> "$O/$label.meta"
}
faulted() { docker logs dsv41-flash-exl3 2>&1 | grep -qE 'error 700|terminating worker|illegal memory' || [ "$(xid_count)" != "$xb" ]; }
rc=0
load_key
vram_sampler "$O/$label.vram" & vs=$!
if server_up DS4_STEP_TIMING=1 "$@"; then
    env_check; metrics_poll & mp=$!
    echo "serving $(date -Is)" >> "$O/$label.meta"
    t=$(date +%s.%N)
    uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --save-histories "$O/$label.histories.json" \
        > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || rc=$?
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-prime.json"
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc) prime_rc=$rc $(date -Is)" >> "$O/$label.meta"
    if [ $rc = 0 ] && ! faulted; then
        uvpy long_decode.py --histories "$H" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" || rc=$?
        echo "coding_rc=$rc $(date -Is)" >> "$O/$label.meta"
        curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-coding.json"
    fi
    if [ $rc = 0 ] && ! faulted; then
        SERVER=external CLIENTS=6 env -u SHELLOPTS bash $REPO/benchmarks/harness/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1 || rc=$?
        echo "c6_rc=$rc $(date -Is)" >> "$O/$label.meta"
    fi
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-final.json"
    faulted && { rc=99; touch "$O/FAULT-$label"; }
    kill $mp; save_ts_log; server_down; copy_cores
else echo "server_up failed" >> "$O/$label.meta"; rc=1; save_ts_log; fi
kill $vs
journalctl -k -b 2>/dev/null | grep -i xid | tail -3 > "$O/$label.xid"
{ echo "xid_after=$(xid_count)"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
echo $rc > "$O/DONE-$label"
