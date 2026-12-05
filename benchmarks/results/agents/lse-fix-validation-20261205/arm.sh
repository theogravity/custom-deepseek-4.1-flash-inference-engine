#!/bin/bash
# arm.sh <label> <kind> [DS4_IMAGE=img] [ENV=VAL...]   (LSE stride fix validation, 2026-12-05)
# kind: prime   fresh boot, cold six-client 404k coding prime (six_streams.py --seed 26611502719397
#               --input 404000 --output 128 --rounds 1)
#       coding  the same prime (--save-histories <label>.histories.json), then long_decode.py on the
#               vllm-gap-coding-20261205 histories, --clients 6 --output 768 --rounds 6
#       gate    fresh boot: 25k C6 (decode.sh CLIENTS=6 WAVES=3 VARY=7, external), then cold ~196k
#               prompt (prompts.sh, external, SEED=$PSEED, PROMPTS=62000,$PSEED)
#       needle100k2k  fresh boot: 100k needles with --max-tokens 2000
#       needle  fresh boot: cold 400k needles (seed 4102, 127000 words) then 100k (seed 3901, 32000 words)
# Harness production.env (+ ENV=VAL), NO_RESTORE=1, GPU core dumps on (no skip_abort), fresh prefix tier per
# boot. Free VRAM every 2 s, /metrics every 30 s, Xid count before/after, cores copied to <label>.core.*,
# FAULT-<label> written on any new Xid, core, fatal CUDA line or client failure.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
H=$REPO/benchmarks/harness
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/lse-fix-validation-20261205 NO_RESTORE=1
export DS4_EXTRA_COMPOSE="-f /tmp/ds4-lse-core.yml"
label=$1; kind=$2; shift 2
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:tp2-r68-lse-fix-20261205}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=$*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
load_key
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
env_watch() {
    for i in $(seq 1 120); do
        docker exec dsv41-flash-exl3 env 2>/dev/null | grep -E '^CUDA_|^DS4_(LAZY|HEAD_PARALLEL|POOL_CLASSES|FLASHINFER|MOE_HEADROOM)' | sort > "$O/$label.env" && [ -s "$O/$label.env" ] && return
        sleep 5
    done
}
vram_sampler "$O/$label.vram" & vs=$!
rc=0; crc=0
if server_up "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    metrics_poll & mp=$!; env_watch & ew=$!
    case $kind in
    prime|coding)
        save=(); [ $kind = coding ] && save=(--save-histories "$O/$label.histories.json")
        t=$(date +%s.%N)
        uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 "${save[@]}" \
            > "$O/$label-coding404k.jsonl" 2> "$O/$label-coding404k.err" || crc=$?
        echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc) prime_rc=$crc" >> "$O/$label.meta"
        if [ $kind = coding ] && [ $crc = 0 ]; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 \
                > "$O/$label-decode.jsonl" 2> "$O/$label-decode.err" || crc=$?
            echo "decode_rc=$crc $(date -Is)" >> "$O/$label.meta"
        fi ;;
    gate)
        SERVER=external CLIENTS=6 WAVES=3 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-25k" > "$O/$label-25k.out" 2>&1 || crc=$?
        echo "decode_rc=$crc $(date -Is)" >> "$O/$label.meta"
        SERVER=external SEED=${PSEED:-424242} PROMPTS="62000,${PSEED:-424242}" env -u SHELLOPTS bash $H/prompts.sh "$label-196k" > "$O/$label-196k.out" 2>&1 || crc=$?
        echo "prompt_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    needle)
        python3 $REPO/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || crc=$?
        echo "needles_400k $(grep summary "$O/$label-needles-400k.jsonl") $(date -Is)" >> "$O/$label.meta"
        python3 $REPO/tools/needles.py --seed 3901 --words 32000 > "$O/$label-needles-100k.jsonl" 2>&1 || crc=$?
        echo "needles_100k $(grep summary "$O/$label-needles-100k.jsonl") $(date -Is)" >> "$O/$label.meta" ;;
    needle100k2k)   # quality.sh's 2k-token retry of the 100k needles (answer budget vs retrieval)
        python3 $REPO/tools/needles.py --seed 3901 --words 32000 --max-tokens 2000 > "$O/$label-needles-100k-2k.jsonl" 2>&1 || crc=$?
        echo "needles_100k_2k $(grep summary "$O/$label-needles-100k-2k.jsonl") $(date -Is)" >> "$O/$label.meta" ;;
    esac
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-final.json"
    kill $mp $ew 2>/dev/null
    sleep 3
    docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; server_down
else rc=1; echo "server_up failed" >> "$O/$label.meta"; docker logs -t dsv41-flash-exl3 > "$O/$label.server.log" 2>&1; server_down; fi
kill $vs 2>/dev/null
log="$O/$label.server.log"
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1
n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/$label.$(basename $f)"; n=$((n+1)); done
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
oom=$(grep -c -i 'out of memory' "$log"); rec=$(grep -c 'MoE allocation OOM' "$log"); exh=$(grep -c 'recovery=exhausted' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU' "$log")
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh fatal_lines=$err client_rc=$crc"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ]; } && touch "$O/FAULT-$label"
echo $rc > "$O/DONE-$label"
