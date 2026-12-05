#!/bin/bash
# arm.sh <kind> <label> [ENV=VAL...]   (second attempt, 2026-12-05; run-arm.sh was the first)
#   kind: native-coding (prime with --save-histories $PRIME_SAVE, then long_decode on $H)
#         native-essay  (long_ctx.sh, WAVES=3)
#         vllm-coding   (long_decode --external --chunk-size 64 on $H against :8001)
#         vllm-essay    (SERVER=external long_ctx.sh, WAVES=3)
# Native arms add GPU core dumps (DS4_EXTRA_COMPOSE), poll native /metrics every 30 s, sample free
# VRAM every 2 s, and copy any core.* out of the prefix tier into release-trace-core-20261205/<label>/.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205 NO_RESTORE=1 DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:latest}
export DS4_EXTRA_COMPOSE="-f /tmp/ds4-vllm-gap-core.yml"
kind=$1; label=$2; shift 2
source $REPO/benchmarks/harness/lib.sh
O=$DS4_BENCH_OUT; H=$O/histories.json; CORES=$REPO/benchmarks/results/agents/release-trace-core-20261205/$label
rm -f "$O/DONE-$label"
{
echo "start $(date -Is) kind=$kind label=$label image=$DS4_IMAGE args=$*"
echo "xid_before=$(xid_count)"
nvidia-smi --query-gpu=index,power.limit --format=csv
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
metrics_poll() { # native JSON /metrics every 30 s once serving
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
vllm_prom() { curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics \
    | grep -E '^vllm:(spec_decode|prefix_cache|external_prefix|prompt_tokens|num_preemptions|generation_tokens|request_success)' | grep -v _created > "$1"; }
native_env_check() { docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DS4_DRAFTER|^DS4_SPEC_K|^DS4_DRAFT_BATCH_SELECT|^DS4_PIN_DRAFTS|^DS4_MOE_STATS' | sort >> "$O/$label.meta"; }
copy_cores() {
    ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
    local f n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; mkdir -p "$CORES"; cp -a "$f" "$CORES/"; n=$((n+1)); done
    echo "cores_copied=$n" >> "$O/$label.meta"
}
rc=0
load_key
vram_sampler "$O/$label.vram" & vs=$!
case $kind in
  native-coding)
    if server_up "$@"; then
        native_env_check; metrics_poll & mp=$!
        t=$(date +%s.%N)
        uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --save-histories "${PRIME_SAVE:-$H}" \
            > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || rc=$?
        echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc) prime_rc=$rc" >> "$O/$label.meta"
        [ $rc = 0 ] && { uvpy long_decode.py --histories "$H" --clients 6 --output 768 --rounds 6 \
            > "$O/$label.jsonl" 2> "$O/$label.err" || rc=$?; }
        curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-final.json"
        kill $mp; save_log "$label"; server_down; copy_cores
    else echo "server_up failed" >> "$O/$label.meta"; rc=1; save_log "$label"; fi ;;
  native-essay)
    if server_up "$@"; then
        native_env_check; metrics_poll & mp=$!
        SERVER=external WAVES=${WAVES:-3} env -u SHELLOPTS bash $REPO/benchmarks/harness/long_ctx.sh "$label" || rc=$?
        curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-final.json"
        kill $mp; save_log "$label"; server_down; copy_cores
    else echo "server_up failed" >> "$O/$label.meta"; rc=1; save_log "$label"; fi ;;
  vllm-coding)
    vllm_prom "$O/$label.prom-before"
    uvpy long_decode.py --external --chunk-size 64 --histories "$H" --clients 6 --output 768 --rounds 6 \
        > "$O/$label.jsonl" 2> "$O/$label.err" || rc=$?
    vllm_prom "$O/$label.prom-after" ;;
  vllm-essay)
    vllm_prom "$O/$label.prom-before"
    SERVER=external WAVES=${WAVES:-3} env -u SHELLOPTS bash $REPO/benchmarks/harness/long_ctx.sh "$label" || rc=$?
    vllm_prom "$O/$label.prom-after" ;;
esac
kill $vs
{ echo "xid_after=$(xid_count)"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
echo $rc > "$O/DONE-$label"
