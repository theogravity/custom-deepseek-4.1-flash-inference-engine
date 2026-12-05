#!/bin/bash
# gate-arm.sh <label> <kind> [DS4_IMAGE=img] [ENV=VAL...]   (lazy-capacity promotion gates, 2026-12-05)
# kind: needle   fresh boot, cold 400k needles (tools/needles.py --seed 4102 --words 127000); misses are
#                rerun with --max-tokens 2000 to tell the answer budget from retrieval
#       mixed    harness mixed.sh (3 x 6 x 100k decode waves, then 6 x 400k prompts + a decode wave), SEED=$SEED
#       essay    harness long_ctx.sh WORDS=127000 WAVES=3 (cold 6 x 400k prime, three essay waves)
#       essayoom harness long_ctx.sh SAMPLE=1 WORDS=32000 WAVES=1 (essay -> 6 x 100k OOM check)
# Production settings (production.env) + ENV=VAL, image default ds4-flash-rs:latest, NO_RESTORE=1, GPU core dumps on
# (no skip_abort), fresh prefix tier per boot (server_up). Free VRAM every 2 s; native /metrics every 30 s.
# After the run: Xid count, OOM / recovery / error lines from the server log, any core.* copied to
# release-trace-core-20261205/<label>/ and FAULT-<label> written.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
H=$REPO/benchmarks/harness
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/lazy-gates-20261205 NO_RESTORE=1
export DS4_EXTRA_COMPOSE="-f /tmp/ds4-arena-ab-core.yml"
label=$1; kind=$2; shift 2
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:latest}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
source $H/lib.sh
O=$DS4_BENCH_OUT; CORES=$REPO/benchmarks/results/agents/release-trace-core-20261205/$label
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') args=$*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
load_key
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
env_watch() { # record the container env once it exists
    for i in $(seq 1 120); do
        docker exec dsv41-flash-exl3 env 2>/dev/null | grep -E '^CUDA_|^DS4_(RECLAIM|LAZY|POOL_CLASSES|STEP_TIMING|MOE_HEADROOM|DECODE_ARENA|FREE_ALL)' | sort > "$O/$label.env" && [ -s "$O/$label.env" ] && return
        sleep 5
    done
}
vram_sampler "$O/$label.vram" & vs=$!
metrics_poll & mp=$!
env_watch & ew=$!
rc=0
case $kind in
needle)
    if server_up "$@"; then
        echo "serving $(date -Is)" >> "$O/$label.meta"
        python3 $REPO/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || rc=$?
        hits=$(grep summary "$O/$label-needles-400k.jsonl")
        echo "needles_400k $hits $(date -Is)" >> "$O/$label.meta"
        if ! echo "$hits" | grep -q '"hits": 5'; then
            python3 $REPO/tools/needles.py --seed 4102 --words 127000 --max-tokens 2000 > "$O/$label-needles-400k-2k.jsonl" 2>&1 || rc=$?
            echo "needles_400k_2k $(grep summary "$O/$label-needles-400k-2k.jsonl") $(date -Is)" >> "$O/$label.meta"
        fi
        docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; server_down
    else rc=1; docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; fi ;;
mixed)
    SEED=${SEED:-7120501} env -u SHELLOPTS bash $H/mixed.sh "$label" "$@" > "$O/$label.out" 2>&1 || rc=$? ;;
essay)
    WORDS=127000 WAVES=3 env -u SHELLOPTS bash $H/long_ctx.sh "$label" "$@" > "$O/$label.out" 2>&1 || rc=$? ;;
essayoom)
    SAMPLE=1 WORDS=32000 WAVES=1 env -u SHELLOPTS bash $H/long_ctx.sh "$label" "$@" > "$O/$label.out" 2>&1 || rc=$? ;;
esac
kill $vs $mp $ew 2>/dev/null
log="$O/$label.server.log"
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; mkdir -p "$CORES"; cp -a "$f" "$CORES/"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b 2>/dev/null | grep -i xid | tail -3 > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire' "$log")
rerr=$(cat "$O/$label.err" 2>/dev/null | grep -c RuntimeError)
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh fatal_lines=$err request_errors=${rerr:-0}"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ]; } && touch "$O/FAULT-$label"
echo $rc > "$O/DONE-$label"
