#!/bin/bash
# run-arm.sh <kind> <label> [ENV=VAL...]
#   kind: native-coding-prime | native-coding | vllm-coding | native-essay | vllm-essay
# native-* start a fresh harness server (production.env + args, empty prefix tier) and stop it after.
# vllm-* use whatever serves on :8001 (SERVER=external). Writes <label>.* and DONE-<label> sentinel.
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205 NO_RESTORE=1 DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:latest}
kind=$1; label=$2; shift 2
source $REPO/benchmarks/harness/lib.sh
O=$DS4_BENCH_OUT; H=$O/histories.json
rm -f "$O/DONE-$label"
{
echo "start $(date -Is) kind=$kind label=$label args=$*"
echo "xid_before=$(xid_count)"
nvidia-smi --query-gpu=index,power.limit,memory.free --format=csv,noheader -i 1,2
} > "$O/$label.meta"
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
rc=0
case $kind in
  native-coding-prime|native-coding)
    server_up "$@" || { echo "server_up failed" >> "$O/$label.meta"; rc=1; }
    if [ $rc = 0 ]; then
      vram_sampler "$O/$label.vram" & vs=$!
      if [ $kind = native-coding-prime ]; then
        t=$(date +%s.%N)
        uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --save-histories "$H" \
          > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || rc=$?
        echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"
      fi
      [ $rc = 0 ] && { uvpy long_decode.py --histories "$H" --clients 6 --output 768 --rounds 6 \
          > "$O/$label.jsonl" 2> "$O/$label.err" || rc=$?; }
      kill $vs
      save_log "$label"; server_down
    fi ;;
  vllm-coding)
    load_key; vram_sampler "$O/$label.vram" & vs=$!
    uvpy long_decode.py --external --histories "$H" --clients 6 --output 768 --rounds 6 \
        > "$O/$label.jsonl" 2> "$O/$label.err" || rc=$?
    kill $vs ;;
  native-essay)
    WAVES=${WAVES:-3} env -u SHELLOPTS bash $REPO/benchmarks/harness/long_ctx.sh "$label" "$@" || rc=$? ;;
  vllm-essay)
    SERVER=external WAVES=${WAVES:-3} env -u SHELLOPTS bash $REPO/benchmarks/harness/long_ctx.sh "$label" || rc=$? ;;
esac
{ echo "xid_after=$(xid_count)"; echo "rc=$rc end $(date -Is)"; } >> "$O/$label.meta"
echo $rc > "$O/DONE-$label"
