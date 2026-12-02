#!/bin/bash
# Shared helpers for the benchmark harness. Source it; do not run it.
#
# Configuration (environment variables, all optional):
#   DS4_BENCH_OUT     output directory (default: benchmarks/harness/out)
#   DS4_ENV_FILE      env file holding the API key: LITELLM_MASTER_KEY or DSV41_API_KEY
#                     (default: ~/llm/models/.env); the server and the clients use it
#   DS4_IMAGE         engine image to test (default: the image named in production.env's comment
#                     is not parsed; set this, e.g. ds4-flash-rs:tp2-round39-20261201)
#   DS4_PROD_CONTAINER  production container stopped before a run (default dsv41-flash-rust)
#   DS4_RESTORE_CMD   command run by restore_production (default: model-cli switch dsv41-flash-rust
#                     when model-cli is installed)
#   DS4_GPUS          host GPU indices sampled for free VRAM (default 1,2)
# Every driver takes ENV=VAL arguments; they are exported after production.env, so they win.
set -o pipefail
HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HARNESS/../.." && pwd)"
OUT="${DS4_BENCH_OUT:-$HARNESS/out}"
ENV_FILE="${DS4_ENV_FILE:-$HOME/llm/models/.env}"
SERVICE=dsv41-flash-exl3
mkdir -p "$OUT" "$OUT/prefix-scratch"
OUT="$(cd "$OUT" && pwd)"; export DS4_BENCH_OUT="$OUT"

load_key() {
    if [ -z "${API_KEY:-}" ] && [ -f "$ENV_FILE" ]; then
        local k
        k=$(grep -E '^(LITELLM_MASTER_KEY|DSV41_API_KEY)=' "$ENV_FILE" | head -1 | cut -d= -f2-)
        [ -n "$k" ] && export LITELLM_MASTER_KEY="$k" DSV41_API_KEY="$k" API_KEY="$k"
    fi
    [ -n "${API_KEY:-}" ] || { echo "no API key: set DS4_ENV_FILE or API_KEY" >&2; return 1; }
}

compose() {
    (cd "$REPO" && docker compose --env-file "$ENV_FILE" -f compose.yml -f deploy/profiles/tp2-prefill.yml \
        -f "$HARNESS/override.yml" ${DS4_EXTRA_COMPOSE:-} "$@")
}

# apply_env ENV=VAL...: production settings first, then the caller's.
apply_env() {
    set -a; source "$HARNESS/production.env"; set +a
    local kv; for kv in "$@"; do export "$kv"; done
    export DS4_TP2_IMAGE="${DS4_IMAGE:?set DS4_IMAGE to the engine image under test}"
    export DS4_HOST_PREFIX_DIR="$OUT/prefix-scratch" DS4_PLANS_DIR="$REPO/plans"
    export DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g)
}

# server_up ENV=VAL...: stop production and any previous harness server, start a fresh one, wait
# until it serves (fails if the container exits).
server_up() {
    load_key || return 1
    apply_env "$@"
    { docker stop -t 240 "${DS4_PROD_CONTAINER:-dsv41-flash-rust}"; docker rm "${DS4_PROD_CONTAINER:-dsv41-flash-rust}"; } >/dev/null 2>&1 || true
    compose down --timeout 240 >/dev/null 2>&1 || true
    rm -rf "$OUT/prefix-scratch"/*
    compose up --no-build -d >/dev/null 2>&1 || return 1
    local i
    for i in $(seq 1 400); do
        docker logs "$SERVICE" 2>&1 | grep -q "^serving" && { sleep 3; return 0; }
        docker ps -q -f name="$SERVICE" | grep -q . || { echo "server exited during boot" >&2; return 1; }
        sleep 5
    done
    echo "server did not come up" >&2; return 1
}

server_down() { compose down --timeout 240 >/dev/null 2>&1 || true; }
save_log() { docker logs "$SERVICE" > "$OUT/$1.server.log" 2>&1 || true; }

# Kernel-log Xid count (GPU faults); 0 when the journal is not readable.
xid_count() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }

restore_production() {
    local cmd="${DS4_RESTORE_CMD:-}"
    if [ -z "$cmd" ] && command -v model-cli >/dev/null; then cmd="model-cli switch dsv41-flash-rust"; fi
    [ -n "$cmd" ] && env -u SHELLOPTS $cmd >/dev/null 2>&1 || true
}

vram_sampler() { # vram_sampler <file> &: free VRAM of the inference GPUs every 2 s
    while true; do nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i "${DS4_GPUS:-1,2}" | tr '\n' ' '; echo; sleep 2; done > "$1"
}
