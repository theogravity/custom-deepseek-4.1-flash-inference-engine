#!/bin/bash
# arm.sh <label> <kind> [DS4_IMAGE=img] [ENV=VAL...]   (candidate r68 flag qualification, 2026-12-05;
# from arena-ab-20261205/arm.sh and lse-fix-validation-20261205/arm.sh)
# Harness: the candidate worktree's (/tmp/ds4-candidate-r68/benchmarks/harness), whose override.yml forwards
# DS4_DECODE_ARENA*, DS4_DRAFT_BATCH_SELECT, DS4_WARMUP_DECODE, DS4_FREE_BATCH*, DS4_SLOT_TABLE_BATCH.
# Every boot: production.env (Round 68a) + DS4_STEP_TIMING=1 DS4_MOE_STATS=1 + the arm's ENV=VAL, GPU core
# dumps on (DS4_EXTRA_COMPOSE, no skip_abort), fresh prefix tier, NO_RESTORE=1 (session.sh restores at the end).
# kind: coding  cold six-client 404k coding prime (six_streams.py seed 26611502719397), long_decode.py on the
#               vllm-gap histories (6 clients, 768 tokens, 6 rounds + warm-up), then 25k C6 (edit_scaling.py
#               --clients 6 --waves 7 --vary 7 via decode.sh SERVER=external); /metrics after each phase
#       warm    decode.sh CLIENTS="1 4 6" WAVES=5 VARY=7 SERVER=external right after boot (warm-up A/B)
#       needle  cold 400k needles (tools/needles.py --seed 4102 --words 127000)
#       essay   long_ctx.sh WORDS=127000 WAVES=3 SERVER=external (6 x 400k essays)
# Free VRAM every 2 s with timestamps, /metrics every 30 s, timestamped server log, Xid before/after,
# cores copied to <label>.core.*, FAULT-<label> on any new Xid, core, fatal CUDA line or client failure.
H=/tmp/ds4-candidate-r68/benchmarks/harness
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/candidate-r68-flags-20261205 NO_RESTORE=1
export DS4_EXTRA_COMPOSE="-f /tmp/ds4-r68flags-core.yml"
label=$1; kind=$2; shift 2
export DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:candidate-r68-20261205}
args=(); for a in "$@"; do case $a in DS4_IMAGE=*) export DS4_IMAGE=${a#DS4_IMAGE=};; *) args+=("$a");; esac; done; set -- "${args[@]}"
source $H/lib.sh
O=$DS4_BENCH_OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
rm -f "$O/DONE-$label" "$O/FAULT-$label"
xb=$(xid_count)
{
echo "start $(date -Is) label=$label kind=$kind image=$DS4_IMAGE image_id=$(docker image inspect $DS4_IMAGE --format '{{.Id}}') revision=$(docker image inspect $DS4_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=DS4_STEP_TIMING=1 DS4_MOE_STATS=1 $*"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,power.limit --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
load_key
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
snap() { curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"; echo "phase_$1 $(date -Is)" >> "$O/$label.meta"; }
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/$label.metrics.jsonl"
}
vram_ts() { while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done > "$O/$label.vram"; }
env_check() { docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DS4_(DECODE_ARENA|DRAFT_BATCH_SELECT|PIN_DRAFTS|WARMUP|FREE_BATCH|SLOT_TABLE_BATCH|LAZY_CAPACITY|STEP_TIMING|MOE_STATS|HOT_PIN|FREE_ALL|HEAD_PARALLEL|MOE_HEADROOM)' | sort > "$O/$label.env"; }
faulted() { docker logs dsv41-flash-exl3 2>&1 | grep -qE 'error 700|terminating worker|illegal memory|Could not retire|Warp MMU' || [ "$(xid_count)" != "$xb" ]; }
vram_ts & vs=$!
rc=0; crc=0
echo "boot_start $(date -Is)" >> "$O/$label.meta"
if server_up DS4_STEP_TIMING=1 DS4_MOE_STATS=1 "$@"; then
    echo "serving $(date -Is)" >> "$O/$label.meta"
    env_check; metrics_poll & mp=$!
    case $kind in
    coding)
        t=$(date +%s.%N)
        uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 \
            > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || crc=$?
        echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc) prime_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap prime
        if [ $crc = 0 ] && ! faulted; then
            uvpy long_decode.py --histories "$HIST" --clients 6 --output 768 --rounds 6 > "$O/$label.jsonl" 2> "$O/$label.err" || crc=$?
            echo "coding_rc=$crc $(date -Is)" >> "$O/$label.meta"; snap coding
        fi
        if [ $crc = 0 ] && ! faulted; then
            DS4_GPUS=1,2 SERVER=external CLIENTS=6 WAVES=7 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1 || crc=$?
            echo "c6_rc=$crc $(date -Is)" >> "$O/$label.meta"
        fi ;;
    warm)
        SERVER=external CLIENTS="1 4 6" WAVES=5 VARY=7 env -u SHELLOPTS bash $H/decode.sh "$label-warm" > "$O/$label-warm.summary" 2>&1 || crc=$?
        echo "warm_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    essay)
        SERVER=external WORDS=127000 WAVES=3 env -u SHELLOPTS bash $H/long_ctx.sh "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        grep -q 'request_errors=0' "$O/$label-400k.out" || crc=${crc/#0/9}
        echo "essay_rc=$crc $(date -Is)" >> "$O/$label.meta" ;;
    needle)
        python3 $REPO/tools/needles.py --seed 4102 --words 127000 > "$O/$label-needles-400k.jsonl" 2>&1 || crc=$?
        echo "needles_400k $(grep summary "$O/$label-needles-400k.jsonl") $(date -Is)" >> "$O/$label.meta" ;;
    esac
    snap final
    kill $mp 2>/dev/null
    faulted && touch "$O/FAULT-$label"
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
scr=$(grep -c -E 'scratch recovery|scratch OOM' "$log")
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU' "$log")
{ echo "cores_copied=$n"; echo "out_of_memory_lines=$oom moe_oom_retry_lines=$rec exhausted=$exh scratch_recovery_lines=$scr fatal_lines=$err client_rc=$crc"
  echo "xid_after=$xa"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
{ [ "$xa" != "$xb" ] || [ "$n" != 0 ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ]; } && touch "$O/FAULT-$label"
# the per-pass MoE census is large: keep it compressed
gzip -f "$log"
echo $rc > "$O/DONE-$label"
