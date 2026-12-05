#!/bin/bash
# run2.sh (boot 2, light tracing: nsys-light.yml): as run.sh boot 1, one boot of ds4-flash-rs:latest (production.env + DS4_NVTX=1 DS4_STEP_TIMING=1) under `nsys launch`
# (benchmarks/harness/nsys.yml) with GPU core dumps (core-compose.yml). Sequence:
#   1. cold prime of the 404k coding fixture (six_streams.py, as vllm-gap-coding-20261205/arm.sh)
#   2. long_decode.py on the A1 histories, 6 measured waves; nsys capture (6 s, CUDA/NVTX/osrt) 3 s into wave 2,
#      capture with CPU sampling 3 s into wave 4
#   3. edit_scaling.py --clients 6 (25k), 6 waves, the same two captures in waves 2 and 4
#   4. long_ctx_decode.py --words 127000 (404k essay), 3 waves, capture 8 s into wave 1
REPO=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
H=$REPO/benchmarks/harness
export DS4_BENCH_OUT=$REPO/benchmarks/results/agents/profile-coding-404k-20261205 NO_RESTORE=1 DS4_IMAGE=${DS4_IMAGE:-ds4-flash-rs:latest}
export DS4_EXTRA_COMPOSE="-f $DS4_BENCH_OUT/nsys-light.yml -f $DS4_BENCH_OUT/core-compose.yml"
source $H/lib.sh
O=$OUT; HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
NS=/opt/nsys/target-linux-x64/nsys
CORES=$REPO/benchmarks/results/agents/release-trace-core-20261205/profile-coding-404k
rm -f $O/DONE2
log() { echo "$(date -Is) $*" >> $O/run2.log; }
uvpy() { (cd $REPO/tools && uv run -q --with tokenizers==0.22.2 python -u "$@"); }
cap() { # cap <name> <seconds> <sample mode> [extra nsys start args]
    local n=$1 d=$2 s=$3; shift 3
    log "nsys start $n sample=$s $*"
    docker exec $SERVICE $NS start --session=ds4 --sample=$s "$@" -o /out/$n --force-overwrite=true >> $O/run2.log 2>&1
    sleep $d
    docker exec $SERVICE $NS stop --session=ds4 >> $O/run2.log 2>&1
    log "nsys stop $n"
}
wait_count() { # wait_count <file> <pattern> <n>
    until [ "$(grep -c "$2" "$1" 2>/dev/null)" -ge "$3" ]; do
        docker ps -q -f name=$SERVICE | grep -q . || return 1
        sleep 0.2
    done
}
metrics_poll() {
    while true; do
        r=$(curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics) && [ -n "$r" ] && echo "{\"t\":\"$(date +%T)\",\"m\":$r}"
        sleep 30
    done >> "$O/metrics2.jsonl"
}
finish() {
    curl -s -m 10 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/metrics2-final.json"
    kill $mp $vs 2>/dev/null
    save_log profile2; server_down
    ls -la "$O/prefix-scratch" > "$O/prefixls2.txt" 2>&1
    local f n=0; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; mkdir -p "$CORES"; cp -a "$f" "$CORES/"; n=$((n+1)); done
    { echo "cores_copied=$n"; echo "xid_after=$(xid_count)"; echo "end $(date -Is) rc=$1"; } >> $O/meta2.txt
    echo $1 > $O/DONE2; exit $1
}
load_key
{ echo "start $(date -Is) image=$DS4_IMAGE $(docker image inspect $DS4_IMAGE --format '{{.Id}}')"; echo "xid_before=$(xid_count)"
  nvidia-smi --query-gpu=index,power.limit,memory.used --format=csv,noheader; } > $O/meta2.txt
vram_sampler "$O/profile2.vram" & vs=$!
log "server_up"
server_up DS4_NVTX=1 DS4_STEP_TIMING=1 || { log "server_up failed"; mp=; finish 1; }
docker exec $SERVICE env | grep -E '^CUDA_|^DS4_(NVTX|STEP_TIMING|DRAFTER|DECODE_INDEX_MMA)' | sort >> $O/meta2.txt
metrics_poll & mp=$!
log "prime"; t=$(date +%s.%N)
uvpy six_streams.py --seed 26611502719397 --input 404000 --output 128 --save-histories $O/histories-prime2.json \
    > $O/b2-coding.prime.jsonl 2> $O/b2-coding.prime.err || { log "prime failed"; finish 2; }
echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> $O/meta2.txt
log "coding decode"
uvpy long_decode.py --histories $HIST --clients 6 --output 768 --rounds 6 > $O/b2-coding.jsonl 2> $O/b2-coding.err & p=$!
wait_count $O/b2-coding.jsonl '"wave": ' 2 && sleep 3 && cap b2-coding404k 6 none
wait_count $O/b2-coding.jsonl '"wave": ' 4 && sleep 3 && cap b2-coding404k-w4 6 none
wait $p || { log "coding decode failed"; finish 3; }
log "25k c6"
python3 -u $REPO/tools/edit_scaling.py --clients 6 --waves 6 --vary 7 > $O/b2-c6-25k.jsonl 2> $O/b2-c6-25k.err & p=$!
wait_count $O/b2-c6-25k.jsonl '"wave": ' 2 && sleep 3 && cap b2-c6-25k 6 none
wait_count $O/b2-c6-25k.jsonl '"wave": ' 4 && sleep 3 && cap b2-c6-25k-w4 6 none
wait $p || { log "25k failed"; finish 4; }
log "done"
finish 0
