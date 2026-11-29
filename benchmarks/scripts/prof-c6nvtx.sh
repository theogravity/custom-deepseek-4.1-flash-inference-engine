#!/bin/bash
# prof-c6nvtx.sh <name> <image> [ENV..]: fresh server, C6 warm-up waves, 4 s Nsight capture (cuda+nvtx) during a C6 wave
set -uo pipefail
name=$1; image=$2; shift 2
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine
for kv in "$@"; do export "$kv"; done
export DS4_TP2_IMAGE=$image $(grep '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env) DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
export DSV41_API_KEY=$LITELLM_MASTER_KEY API_KEY=$LITELLM_MASTER_KEY
C="docker compose --env-file /home/theo/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml -f /tmp/c46/override.yml -f /tmp/c46/nsys-nvtx.yml"
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1 || true
$C down --timeout 240 >/dev/null 2>&1 || true
$C up --no-build -d --wait >/dev/null
python3 tools/edit_scaling.py --clients 6 --waves 2 > /tmp/c46/$name-warm.jsonl
python3 tools/edit_scaling.py --clients 6 --waves 3 > /tmp/c46/$name-c6.jsonl &
sleep ${DELAY:-12}
docker exec dsv41-flash-exl3 /opt/nsys/target-linux-x64/nsys start --session=ds4 --sample=process-tree --backtrace=dwarf -o /out/$name --force-overwrite=true
sleep ${DUR:-4}
docker exec dsv41-flash-exl3 /opt/nsys/target-linux-x64/nsys stop --session=ds4 >/dev/null
wait
cd /tmp/c46 && nsys export -t sqlite -o $name.sqlite --force-overwrite=true $name.nsys-rep >/dev/null 2>&1
python3 /tmp/c46/util.py $name.sqlite > $name.summary 2>&1
python3 /tmp/c46/nvtx.py $name.sqlite > $name.nvtx 2>&1
