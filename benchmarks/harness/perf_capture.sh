#!/bin/bash
# perf_capture.sh <label> [ENV=VAL...]
# Host CPU profile of the engine during 6 x ~400k decode (perf record with DWARF call graphs).
# Needs kernel.perf_event_paranoid <= 1 (sudo sysctl kernel.perf_event_paranoid=1).
# Symbols: the engine binary lives in the image; this extracts it into $OUT/symfs so that
# `perf report --symfs=$OUT/symfs` resolves it (CUDA libraries are taken from the host).
H="$(dirname "$0")"; source "$H/lib.sh"
label=$1; shift
server_up "$@" || exit 1
python3 "$REPO/tools/long_ctx_decode.py" --seed 4242 --words "${WORDS:-127000}" --waves 2 > "$OUT/$label-ld.jsonl" 2>&1 &
until grep -q '"prime"' "$OUT/$label-ld.jsonl" 2>/dev/null; do sleep 5; done
sleep 15
perf record -F 999 --call-graph dwarf,32768 -p "$(pgrep -x ds4-flash-rs | head -1)" -o "$OUT/$label.perf.data" -- sleep "${DUR:-6}"
wait; server_down
S="$OUT/symfs"; mkdir -p "$S/usr/local/bin" "$S/usr/lib/x86_64-linux-gnu" "$S/usr/local/cuda/targets/x86_64-linux/lib"
cid=$(docker create "$DS4_IMAGE"); docker cp "$cid:/usr/local/bin/ds4-flash-rs" "$S/usr/local/bin/"; docker rm "$cid" >/dev/null
for f in /usr/lib/x86_64-linux-gnu/libcuda.so.* /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.*; do [ -f "$f" ] && cp -L "$f" "$S$f"; done
perf report -i "$OUT/$label.perf.data" --symfs="$S" --no-children --sort dso,sym -g none --stdio 2>/dev/null | grep "%" | head -40 > "$OUT/$label.perf.txt"
perf script -i "$OUT/$label.perf.data" --symfs="$S" -F tid,ip,sym 2>/dev/null > "$OUT/$label.perf.stacks"
python3 "$H/analysis/perf_cuda_api.py" "$OUT/$label.perf.stacks" | tee -a "$OUT/$label.perf.txt"
[ -n "${NO_RESTORE:-}" ] || restore_production
