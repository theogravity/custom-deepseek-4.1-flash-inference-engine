# Slot-pool reuse dependencies and the fenced build's fault (2026-12-04)

## Question

Why does the stream-fenced expert-slot retirement (committed to `main` in `71ea4bd`, never promoted) collapse six-client decode to a constant ~116 tok/s after a 400k prime, and can the fence be kept at `latest` speed?

## Mechanism found in the source

With `DS4_FREE_ALL_DEVICES=1` the fenced build routes every evicted expert slot through `ds_pool_free_batch()`: the free is queued with `cudaFreeAsync` on a per-device retire stream after that stream waits on events recorded on every registered stream of both GPUs, including each device's legacy stream (`ds_stream()` is the legacy default stream outside graph capture). The next slot allocation is `cudaMallocAsync` on the owner's compute stream. The CUDA memory pool's default `cudaMemPoolReuseAllowInternalDependencies` policy lets that allocation take the just-freed block by making the compute stream wait for the free, so GPU 1's decode stream waits for GPU 2's queued work and vice versa on every slot replacement.

This only bites when slots are freed rather than reused in place. `DeviceCache` reuses an evicted equal-size slot pointer directly for the next upload (`reuse = Some(old)`), so ordinary coding decode frees little. After a six-client 400k prime the cache is full of half-size prompt rank shards (`DS4_PREFILL_SHARD_SHARE=0.7`, `DS4_EVICT_RANK_FIRST=1`); every decode miss then frees a rank shard and allocates a full slot, which is exactly the free-then-allocate pattern that couples the GPUs. `latest` (`dc75087`) frees and allocates on the same stream, so no dependency is added.

## Candidate

`ds4-flash-rs:slot-pool-nodeps-20261204` (`sha256:0b3a5f3f5db98e83688011bdc6f19b4818741d4e554558077da5a0a727230bde`) is `main` at `0615863` plus a 21-line change in `native/moe.cu`: `configure_slot_pool()` sets `cudaMemPoolReuseAllowInternalDependencies=0` on the slot pool when `DS4_SLOT_POOL_INTERNAL_DEPS=0`. The default keeps CUDA's behaviour, so the same image serves as the fence control. With the flag off, a retired block is reused only after its retirement has completed (opportunistic reuse); until then the allocation grows the pool.

The two-GPU lifetime regression passed with the flag off and on, both the `dc75087` version and the `main` version (the committed `tests/pooled_lifetime.cu` referenced `ds_create_slot_stream`, which exists only in the discarded v8 experiment; the test now uses the ordinary registered stream and builds against `main` again). The `main` version's async-slot trials, which free a slot while a blocked peer reader holds it, passed in both owner directions with the flag off.

## Protocol

Same as the isolated v8/`latest` runs: a fresh, empty host prefix directory per arm, seed 9061204, `tools/six_streams.py --input 400000 --output 800 --rounds 2` (cold six-client 400k prime, then an exact warm repeat) followed by `tools/six_streams.py --output 256 --rounds 7` (six-stream coding decode). Compose settings are the production profile with `DS4_FREE_ALL_DEVICES=1`, `DS4_ASYNC_TRANSIENTS=0`, `DS4_SLOT_ASYNC_ALLOC=1`, 1 GiB expert headroom, 600 W per GPU. Arms ran sequentially, one fresh boot each, in the order `latest`, candidate (flag off), candidate image with the flag at its default. Not a power-controlled bracket.

## Results

| Arm | Cold prime | Warm repeat | Six-stream decode rounds (tok/s) | Median | Min free MiB (GPU 1 / 2) | Errors / new Xids |
|---|---:|---:|---|---:|---:|---:|
| `latest` | 215.12 s | 6.98 s | 250.4, 273.5, 284.5, 277.3, 279.0, 285.1, 281.2 | 279.0 | 798 / 832 | 0 / 0 |
| Candidate, `DS4_SLOT_POOL_INTERNAL_DEPS=0` | 215.45 s | 7.05 s | 167.1, 273.1, 262.0, 203.4, 119.4, 119.2, 118.1 | 203.4 | 788 / 596 | 0 / 0 |
| Same image, flag default (fence control) | **Xid 31 ~170 s into the prime** | — | — | — | 920 / 894 | 6 incomplete streams / **1** |

Every completed round on both arms passed the harness quality and concurrency checks, and all six output hashes were identical across all rounds and both arms. Cold prime and warm repeat match `latest` within 0.3% and 1%.

**Decode:** the flag recovers rounds 1 to 3 to `latest` level (273 / 262 tok/s), which confirms the pool-dependency coupling as the mechanism behind the earlier immediate collapse (v8 fell to 126 tok/s by round 2). The plateau still arrives at round 4. The VRAM trace shows GPU 2 free memory dropping from ~1,000 MiB to ~600 MiB exactly when the plateau starts and staying there: with reuse delayed until retirement completes, each step's slot churn grows the pool until physical memory reaches the headroom floor, after which allocations go through the OOM-recovery path (device synchronisation and pool trim) on every miss. Either pool policy therefore ends in lock-step; the fence design itself, waiting on both devices' whole streams, is the problem.

**Fault:** the fence-control arm reproduced the open fault with the fenced retirement active and more than 890 MiB free on both GPUs. The worker logged `Could not retire plain CUDA memory (drain device after stream-fence failure, error 700); terminating worker`, and the kernel recorded Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_READ` on GPU 2 (`PCI:0000:f1:00`, GPC0, `0x7893_3d26b000`) at 20:50:11 PST during prompt processing of the six 400k inputs. The earlier fenced-build passes were therefore not evidence that the slot fence fixes the fault. All three faults recorded on 2026-12-04 (01:08 six-client edit warm-up, 12:11 single 400k needle prefill, 20:50 six-client 400k prime) occurred while prompts were being processed, none during pure decode.

## Decision

**Do not promote.** `latest` (`sha256:e5e1c374…`, source `dc75087`) and the production template are unchanged. The flag stays at CUDA's default in `main`; it is a diagnostic, not a fix. Stop investing in the stream-wide slot fence: it is slow under either pool policy and does not prevent the fault. Note that `main` has carried the unpromoted batched fence since `71ea4bd`, so a build from `main` is not the production image.

## Next

1. Instrument the prompt path for the fault: keep a ring buffer of physical frees and pool trims (pointer, size, path, stream) and dump it when the sticky error 700 appears, so the Xid address can be matched offline. Candidates to cover: `ds_free` plain retirement, `cudaMemPoolTrimTo` in `ds_slot_pool_release`, and the warm-up `idle transients released` path.
2. The equal-size direct slot reuse (`reuse = Some(old)`) overwrites a slot with a new upload without any reader fence. It cannot produce an unmapped-page fault but is a write-after-read hazard for peer shard builders; check it separately.
3. If slot fencing is still wanted, fence per slot (events recorded by the readers that actually touch a slot) rather than per stream.

## Decision 2026-12-05

The batched slot fence was removed from the production line (branch `prod/drop-slot-fence`) because it is slow (−27 to −57 % on post-400k decode) and does not fix the fault (the fenced build reproduced Xid 31 here, and the [coding-prime release trace](release-trace-coding-20261205.md) showed the faulting address was never mapped by the process). On that branch `ds_slot_free` again routes through `ds_pool_free` only with `DS4_ASYNC_TRANSIENTS=1`, exactly as `dc75087` (production `latest`) does; `ds_slot_free_batch`, `ds_pool_free_batch` and the Rust `free_slots` batching are gone, and the eviction loops in `reserve`, the capacity cap-evict, `promote` and `upload` free each slot inline as before. The pool-deps flag (`DS4_SLOT_POOL_INTERNAL_DEPS`) and the release trace (`DS4_RELEASE_TRACE`, `ds_release_trace_exit` on fail-stop paths) remain. `ds_pool_free` keeps the fail-stop exit on CUDA errors that `main` added; its success path is the `dc75087` one.

## Receipts

Raw runs, compose files, the runner script, the candidate patch and image IDs: [`results/agents/slot-pool-internal-deps-20261204/`](../results/agents/slot-pool-internal-deps-20261204/). Worktree used for the build: `/tmp/ds4-pool-deps-20261204` (`0615863` plus the patch).
