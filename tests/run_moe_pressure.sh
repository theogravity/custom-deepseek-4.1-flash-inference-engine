#!/usr/bin/env bash
# A recipe-enabled libds4.a supplies the production peer and shard code.
set -euo pipefail
cd "$(dirname "$0")/.."
archive=${1:?supply the absolute path to a recipe-prefill libds4.a}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cuda=${CUDA_HOME:-/usr/local/cuda}
features=()
nm -g --defined-only "$archive" > "$scratch/symbols"
if grep -q ' T ds4_attn_flash_mirror$' "$scratch/symbols"; then
    features+=(-DTEST_FLASH_MIRROR)
fi
"$cuda/bin/nvcc" -std=c++17 -arch=sm_120f "${features[@]}" -c tests/moe_pressure.cu -o "$scratch/test.o"
wrap=()
while read -r symbol; do wrap+=(-Xlinker "--wrap=$symbol"); done < <(
    nm -g --defined-only "$scratch/test.o" | sed -n 's/.* T __wrap_//p'
)
"$cuda/bin/nvcc" --cudart shared "$scratch/test.o" "$archive" "${wrap[@]}" \
    -lcublasLt -lcublas -lcuda -ldl -o "$scratch/moe_pressure"
export CUDA_VISIBLE_DEVICES="" DS4_SLOT_ASYNC_ALLOC=0 DS4_FREE_ALL_DEVICES=0 DS4_STAGE_STREAM=0
export DS4_XFER_COLLECT=1 DS4_COLLECT_SLICES=2 DS4_HALF_COLLECT=1 LD_LIBRARY_PATH="$cuda/lib64:${LD_LIBRARY_PATH:-}"
DS4_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure"
if (( ${#features[@]} )); then DS4_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" flash-mirror; fi
DS4_ASYNC_TRANSIENTS=0 DS4_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" plain-retirement
DS4_ASYNC_TRANSIENTS=1 "$scratch/moe_pressure" pooled-collect
DS4_SLOT_ASYNC_ALLOC=1 DS4_ASYNC_TRANSIENTS=1 "$scratch/moe_pressure" slot-pressure
DS4_RECIPE_ASYNC_META=1 DS4_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" cold-recipe
DS4_RECIPE_ASYNC_META=0 DS4_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" cold-recipe
