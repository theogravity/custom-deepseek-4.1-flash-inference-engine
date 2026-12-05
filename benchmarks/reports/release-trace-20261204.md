# Release trace: attributing the prompt-path Xid 31 (2026-12-04)

## Question

Which memory does the recurring `Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_READ` read after it was unmapped? The fault reproduces during six-client 400k prompt processing on both `latest` and the fenced `main` build, and no lifetime fence so far has stopped it.

## Instrument

`native/release_trace.cuh` is pre-included into every native translation unit (`build.rs`, `-include`). Macros redirect `cudaMalloc`, `cudaMallocAsync`, `cudaMallocFromPoolAsync`, `cudaFree`, `cudaFreeAsync`, `cudaMemPoolTrimTo`, `cudaHostAlloc`, `cudaMallocHost` and `cudaFreeHost` to wrappers that call the real function and append an entry (wall-clock ns, device, kind, pointer, size, stream, result, call site) to a 65,536-entry ring. The three Rust-side allocation sites (expert-cache kernel scratch, TP2 rank I/O and receive buffers, the TP2 host bounce buffer) and the two Rust-side raw frees in `scratch_preflight.rs` call exported wrappers (`ds_trace_cuda_malloc` and friends) with a tag. Freed pointers inherit their recorded size. Recording is off unless `DS4_RELEASE_TRACE=1`; the only cost otherwise is one branch per call.

The ring is printed once, to stderr, when a traced call returns error 700 or when any of the engine's fatal "terminating worker" paths runs (`ds_release_trace_exit`), followed by the live allocation map and `/proc/self/maps`. `tools/match_release_trace.py <server.log> <fault address>` lists every traced range that ever covered the address, whether it was live at the dump, and which process mapping contained it. A pure-CUDA check program confirmed device, pinned-host and tagged Rust entries are recorded with sizes and call sites.

## Reproduction protocol

`main` at `fa4dfac` plus the trace, image `ds4-flash-rs:release-trace-v2-20261204` (the first fault below used the v1 image, `release-trace-20261204`, without host or Rust coverage). Production settings (fence at its default, 1 GiB expert headroom, `DS4_FREE_ALL_DEVICES=1`, `DS4_ASYNC_TRANSIENTS=0`), `DS4_RELEASE_TRACE=1`, fresh empty prefix directory per attempt, `tools/six_streams.py --seed 9061204 --input 400000 --output 800 --rounds 1` (cold six-client 400k prime), stop at the first new Xid. Each attempt takes about five minutes.

## Results

| Batch | Image | Settings | Attempts | Faults |
|---|---|---|---:|---:|
| v1 | `release-trace-20261204` | production | 2 | 1 (attempt 2, 21:15:09 PST) |
| v2 | `release-trace-v2-20261204` | production | 4 | 0 |
| v2 | `release-trace-v2-20261204` | `DS4_MOE_HEADROOM_MIB=512` | 4 | 0 |
| v3 | `release-trace-v2-20261204` | production, with a `/proc/<pid>/maps` snapshot 165 s into each prime | 8 | 0 |
| v4 (2026-12-04/05) | `release-trace-v2-20261204` | production, with map snapshots | 9 | 0 |

Primes that completed took 214.3 to 215.5 s each. Today's two faults on this protocol (20:50:11 on the fence control, 21:15:09 here) both occurred about 170 s into the prime, when each client is roughly 320k tokens into its 400k prompt.

### The 21:15:09 fault

Kernel log: Xid 31 on GPU 2 (`PCI:0000:f1:00`, container device 1, the TP2 peer), `GPC2 GPCCLIENT_T1_1`, address `0x7d9f_cbc8c000`, `FAULT_PDE ACCESS_TYPE_VIRT_READ`. The worker noticed it as `Could not retire peer work (700)` in `ds_moe_peer_end` and dumped 25,674 trace entries (no ring wrap, so every traced call since process start is present) and 12,174 live ranges.

- **No traced device allocation ever covered the address.** Not an expert slot (10,498 `cudaMallocAsync` entries), not plain scratch (6,506 `cudaMalloc` entries), not an attention buffer, peer-index mirror, cold ring or TP2 peer buffer, and nothing live at the dump covered it. The 25 frees whose allocation predates the trace (Rust-allocated kernel scratch and rank buffers regrown through `ds_free`) do not cover it either, even allowing 16 GiB.
- The address lies **above every traced device range** (device 0 up to `0x7d31_81a0_0000`, device 1 up to `0x7d33_44e0_0000`).
- Pool trims in the last seconds released nothing (reserved memory stayed at 69,524,783,104 bytes before and after every `cudaMemPoolTrimTo`).
- Activity on device 1 in the 100 ms before the fault: attention buffer growth (`attention.cu:49`, 256 KiB each) and plain workspace allocations; on device 0, three large plain allocations (480 MiB and two of 108 MiB). Two peer-index mirror discards (`attention_peer_index.cuh:60`, 25 MiB each) happened 1.9 and 3.8 s earlier; neither covered the address.

So the unmapped page the GPU 2 kernel read was never device memory the engine allocated. The remaining candidates are pinned host memory read directly over UVA (the engine does this: the 1.23 GiB embedding table is a mapped pinned host buffer read by `gather_embed`, and pinned slabs and staging buffers are freed and regrown in the prompt path), the Rust-side kernel-scratch / rank buffers if one was live, or a stale pointer in a descriptor. The v2 trace covers the first two; the process map in the dump classifies the third.

### Sixteen fault-free attempts on the v2 image

The v2 image completed 16 consecutive cold primes (4 production, 4 at 512 MiB headroom, 8 production with map snapshots) without a fault, while the v1 image faulted on its second attempt and the untraced fence control faulted on its first. Today's overall rate on this protocol is 2 faults in 18 six-client 400k primes (the fenced source), plus one on `latest` during a 400k needle prefill. Sixteen clean runs at a 1-in-9 rate has about a 15% probability by chance, so a timing effect of the v2 Rust-side wrappers cannot be excluded, but neither is it established. The loop should keep running on the v2 image; a fault there will carry host, Rust and process-map coverage.

### What the process map says about the 21:15:09 address

A mid-prime `/proc/<pid>/maps` snapshot (`v3-prod-1.maps`, 856 mappings, 869 GiB of address space) shows the layout this engine has in every run: two ~190 GiB `PROT_NONE` device reservations at low addresses (where the traced `0x4_2000_0000` and `0x33_aee0_0000` pointers fall), further device reservations of 1 to 30 GiB in the high `mmap` region, then 62 GiB of pinned host memory (`/dev/zero (deleted)` shared mappings: the 60.8 GiB pinned hot set and the 1.23 GiB embedding table), then the read-only `mmap`s of the 48 checkpoint shards (two of 51.6 GiB, the rest 1 to 5 GiB), then libraries and stacks. In the faulting process the device allocations topped out at `0x7d33_44e0_0000` and the fault address sat 434 GiB above that. Applying the same offset to the snapshot's top device reservation lands above the pinned host region, in or just past the checkpoint `mmap`s. Address-space layout randomisation shifts regions between processes, so this is suggestive only: the GPU 2 kernel most likely read a **host** address that was not GPU-mapped, either a pageable checkpoint page, or pinned memory that had been released. Checkpoint host pointers are only ever passed to `cudaMemcpyAsync` (copy engine) in the native prompt path, never to kernels, which does not fit a GRAPHICS-engine fault; a stale or corrupted pointer reaching a kernel through a descriptor remains possible. The next faulting dump settles this directly because it prints the process map of the faulting process.

### v4 follow-up: 25 fault-free primes on the v2 image (2026-12-04/05)

A further loop (labels `v4-prod-1` to `v4-prod-9`, 23:45 to 00:36 PST) ran the same protocol on the same image (`release-trace-v2-20261204`, `sha256:a6925ed8…`) with production settings and map snapshots. All nine primes completed (214.5 to 215.3 s, client exit 0), no trace dump, no new kernel Xid (the boot's Xid count stayed at 5). The loop was then stopped on request: the runner was killed after the `v4-prod-9` summary line, and the `v4-prod-10` container it had just started was removed during boot, before any request was sent. No fault landed, so there is no matcher output or address classification from this round.

The v2 image has now completed **25 consecutive cold six-client 400k primes without a fault** (8 in the v2 batch, 8 in v3, 9 in v4). The non-v2 runs on the same protocol faulted twice in three primes (the untraced fence control on its first prime, the v1 trace image on its second). If the v2 image faulted at today's pooled protocol rate of about 1 in 9, 25 clean primes would occur by chance with probability (8/9)^25, about 5%. This makes it the leading explanation that the v2 image's additional instrumentation (the Rust-side traced wrappers for kernel scratch, TP2 rank I/O and receive buffers, the TP2 host bounce buffer and the raw frees in `scratch_preflight.rs`, plus pinned-host recording) shifts allocation timing enough to hide the race. This is not proven: the v1 image faulted once in only two attempts, and the non-v2 sample is very small.

**Recommendation.** The next time the GPUs are free, run the loop on the v1-style image (`ds4-flash-rs:release-trace-20261204`, native-only tracing without Rust wrappers), or on a v2 build with only the Rust wrappers removed. If the fault returns there and not on v2, the Rust-side allocation timing is part of the race, and the Rust allocation sites become the place to look. Also keep the process-map dump, which is native-only and does not alter timing, so the next catch can be classified exactly. Until a dump with a process map exists, the attribution stays at "a host-side address, not engine-allocated device memory".

### 2026-12-05: a dump with the faulting process map (coding prime)

On the native-only trace image (`release-trace-native-20261205`, Rust wrappers reverted), the cold six-client 404k **coding** prime faulted on its third attempt, 115.5 s in, on device 1 (Xid 31 at `0x786f_95913000`). The dump settles the classification: **the address was outside every mapping of the faulting process**, 109.6 GiB above `ld.so` (the top of the `mmap` area) and 547 GiB above the device region, and the process had released no pinned host memory at all (49 `host_alloc`, 0 `host_free`). The fault therefore comes from a bad pointer value (a computed out-of-range address, or a stale value loaded from a descriptor), not from a use-after-free of device, pinned or checkpoint memory, and no lifetime fence can fix it. The next step is a lightweight GPU core dump to name the faulting kernel. [Coding-prime catch](release-trace-coding-20261205.md)

## Hazards found while reading

- `src/moe/scratch_preflight.rs` (pressure release): evicts an expert slot and frees it with a raw synchronous `cudaFree`, bypassing `ds_slot_free` and every reader fence; the comment assumes all users have finished. It also frees drained plain buffers raw. Both now go through traced wrappers, so a fault on either shows its tag.
- `src/moe.rs` promotion and upload paths reuse an evicted equal-size slot pointer in place (`reuse = Some(old)`) and write the new expert into it on the promote or upload stream without waiting for any reader of the old contents. This cannot produce an unmapped-page fault but is a write-after-read hazard for peer shard builders and prompt staging.
- `ds4_index_peer_finish` only synchronizes the peer's legacy stream before the owner may free key, query and output buffers; any index work issued to a non-blocking stream on the peer would be uncovered.

## Decision

No production change. The trace stays in `main` behind `DS4_RELEASE_TRACE` (default off). After 25 fault-free primes on the v2 image, the loop was paused on 2026-12-05 because the fault proved too hard to reproduce with that image. The next attempt should use the v1-style native-only trace image (see the v4 follow-up).

## Receipts

[`results/agents/release-trace-20261204/`](../results/agents/release-trace-20261204/): per-attempt `*.server.log` (the 21:15:09 dump is in `prod-2.server.log`), `*.xid`, `*.vram`, `*-cold400k.jsonl`, v3/v4 `*.maps` snapshots, `summary.log`. Worktree `/tmp/ds4-release-trace-20261204`.
