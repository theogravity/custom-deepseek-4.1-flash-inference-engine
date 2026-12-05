#!/bin/bash
# Pre-qualification GPU tests of candidate/r68 (docs/candidate-r68-2026-12-05.md), host GPUs 1,2 only.
cd /tmp/ds4-candidate-r68
export CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID
F="--release --locked --features recipe-prefill,flashinfer-prefill"
t() { name=$1; shift; echo "=== $name $(date -Is)"; "$@"; echo "=== $name rc=$?"; }
t free_batch env DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_VISIBLE_DEVICES=1,2 nice -n 19 cargo test $F cuda_batched_reclaim_waits_for_peer_side_stream -- --ignored --nocapture
t slot_table env DS4_GPU_SLOT_TABLE=1 CUDA_VISIBLE_DEVICES=1 nice -n 19 cargo test $F cuda_slot_table_batch_matches_host_map -- --ignored --nocapture
t peer_side env DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_VISIBLE_DEVICES=1,2 nice -n 19 cargo test $F peer_side_stream_reads -- --ignored --nocapture
t lse env DS4_TEST_DEVICE=0 CUDA_VISIBLE_DEVICES=1 nice -n 19 cargo test $F -- --ignored cuda_flash_head_parallel_lse cuda_flash_mla_matches_cpu_mean
t arena env DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_VISIBLE_DEVICES=1,2 nice -n 19 cargo test $F cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads -- --ignored
echo ALL_DONE
