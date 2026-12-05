# Host time inside `res_acquire` (lever 3, 2026-12-05)

TODO item 1, lever 3 of the [404k coding profile](../benchmarks/reports/profile-coding-404k-20261205.md):
"shrink the host code in expert acquisition", estimated at 5–8 ms of a ~101 ms six-stream 404k
coding step. Branch `experiment/acquire-host-time` (on `experiment/decode-arena`, d5617b1).
**Status: built and unit-tested on the CPU; not run on a GPU.** Every behaviour change is behind a
flag that defaults to off. The one default-on change (the `Key` hasher) is a pure refactor.

## Answer

The profile's "host code 12.0 ms" in `res_acquire` is not mainly LFU, hash or route bookkeeping.
That Rust work measures about 1 ms per step on the CPU (below). Almost all of the range's cost,
including most of its "host code", follows the number of CUDA API calls. 26,000 of the range's
28,500 calls per step come from one place: each pooled transient that `capacity()` reclaims is
freed through `ds_free`, and in production (`DS4_FREE_ALL_DEVICES=1`) every `ds_free` builds its
own all-stream fence. That costs 14 event records, 14 stream waits, an event create/record/destroy,
a query and ~29 `cudaSetDevice` calls for each of ~21 buffers per layer. One fence per reclaim
covers the same buffers equally well, because they left the pool under its mutex before the
fence was taken. That is the main implementation here (`DS4_FREE_BATCH=1`).

The host code in `res_acquire` per API call is the same at both contexts: 11.95 ms / 28,522 calls
= 0.42 µs at 404k and 6.78 ms / 16,435 = 0.41 µs at 25k. The profile measured ~0.35–0.43 µs of
light-trace overhead per cheap call. So most of the traced "host code" is tracer and
untraced-driver time around those calls (`cudaSetDevice`/`cudaGetDevice` inside `join_reader` are
not in the range's API table), not engine logic.

## Attribution (per decode step, light trace, from `range-api.txt`)

`res_acquire` is the NVTX range from the route read-back to the last descriptor build in
`forward_resident` (`src/moe.rs:3737`–`3930`). 39.9 layer passes per step. 404k = 6 × 404k coding
(~41 rows); 25k = C6 code edits (~63 rows). Line numbers are on this branch.

| Cost | Where (file:line) | 404k ms / calls per step | 25k ms / calls | Per layer at 404k | Lossless reduction? |
|---|---|---:|---:|---|---|
| **`cudaFree`** | `collect_deferred` `native/dense.cu:173`, reached from `ds_free` (`:251`, path `:298`) ← `Allocation::drop` `src/runtime.rs:550` ← `Pool::reclaim` (`:668`) ← `reclaim_rank_headroom` `src/moe.rs:697` ← `DeviceCache::capacity` (`:1677`) | **14.24 / 852** | 7.81 / 485 | 21.3 buffers, 357 µs | No. Same buffers must go back to the driver (that is the decode arena, lever 1). Evicted slots use `cudaFreeAsync` via `ds_slot_free_batch` (`native/moe.cu:787`), already one fence per eviction batch, ~9 per step |
| **Event records** | `join_reader` `native/pool_lifetime.cuh:55` (14 reader tails per free) + the `done` event in `ds_free` | **5.07 / 12,799** | 2.69 / 7,335 | 320 (= 15.0 per free) | **Yes, `DS4_FREE_BATCH`**: 15 per reclaim instead of per buffer |
| **Stream waits** | `join_reader` (retire stream waits each tail) | **5.50 / 11,946** | 2.95 / 6,846 | 299 (= 14.0 per free) | **Yes, `DS4_FREE_BATCH`** |
| Event query | `collect_deferred` (every queued fence, on every free) | 1.61 / 920 | 0.93 / 586 | 23 | Yes, `DS4_FREE_BATCH` (one entry per reclaim) |
| Event create / destroy | `ds_free` `done` event; destroyed in `collect_deferred` | 0.49 / 853 + 852 | 0.28 / 489 + 485 | 21 + 21 | Yes, `DS4_FREE_BATCH`. Pooling the `done` events would save the same 2 calls per free but leave the other ~30 |
| `cudaSetDevice` ×2 per reader | `join_reader` | not traced; ~25,000 calls | ~14,000 | ~600 | Yes, `DS4_FREE_BATCH` (a join per reclaim). Grouping readers per device would also halve them; not done (allocator lifetime code, small gain once batched) |
| **`cudaMemGetInfo`** (+ 2 pool attribute reads) | `available_bytes` `native/moe.cu:576` via `ds_moe_cache_bytes`: `capacity()` on primary and peer, plus the re-measure after a reclaim in `reclaim_rank_headroom` | **3.60 / 120** (30 µs each) | 3.12 / 115 | 3 | **No.** The re-measure sees the deferred frees that have completed and the slot pool's stream-ordered frees, which arithmetic cannot predict. Skipping it changes `capacity` and therefore evictions. `DS4_LAZY_CAPACITY=1` already skips the whole call on miss-free layers |
| Kernel launches | `ds_moe_build_decode` ×2 per layer (80 per step) + `ds_slot_table_set` (`native/moe.cu:940`) from `mirror_slot` `src/moe.rs:1894`, ~2 per expert fetch (one for the victim, one for the new slot) | 0.50 / 136 (80 + 56) | 0.34 / 87 (80 + 7) | 3.4 | Slot-table part: **`DS4_SLOT_TABLE_BATCH`** (one launch per device per layer with a miss) |
| `cudaMemcpyAsync` / `cudaMallocAsync` | miss uploads (`upload_slot` `src/moe.rs:2057`), slot allocation (`DS4_SLOT_ASYNC_ALLOC=1`) | 0.15 / 29, 0.11 / 15 | 0.03 / 4, 0.11 / 3 | <1 | No (the fetches themselves) |
| **Host code** (no CUDA call) | all of the range | **11.95** | 6.78 | 300 µs | Mostly per-call overhead (above). Rust parts below |
| ↳ LFU touch per routed expert (hit path: `touch` `:1972` → `record_access` `:1979`: slot lookup, frequency bump, `BTreeSet` remove/insert, pinned check, two sibling formats, slot insert) | | ~4–7k hits × 157 ns = **0.6–1.1** | similar | 100–170 hits, 16–27 µs | **Yes, `KeyHasher`** (default on, pure refactor): 157 → 38–52 ns per hit |
| ↳ Eviction candidate search (`eviction_candidate_matching` `:1605`, pinned keys already out of the order since round 36) | | 15–18 ns per search × ~30 | | <1 µs | Not needed: the first entry almost always qualifies. With the faster hasher 6–8 ns |
| ↳ Route bookkeeping (`routes_from_gpu` `:4774` + counting sort, owner partition, per-device unique lists, ~10 small `Vec`s) | | 1.6 µs × 40 = **0.07** | | 1.6 µs | Not worth changing |
| ↳ Miss bookkeeping (`checkpoint_parts` `:2203` name lookups, eviction loop, `publish_slot`) | | ~2 µs × 30 fetches = **0.06** | 0.01 | <2 µs | Not worth changing |
| ↳ `Arc<Weights>` clone per acquired expert, `rt.moe_cache.device()` lookups, `format!` in `dispatch_sync` | | <0.05 | | | Clone hoisted to once per device (pure refactor); the rest left |

CPU figures are from `moe::tests::acquire_host_bench` (ignored test, `--release`, a hot loop: an
LFU cache with 4,000 pinned + 1,200 evictable keys, 60 hits per layer). They are lower bounds: on
the engine thread these structures sit between ~700 CUDA calls per layer and run with colder
caches. Hits per step assume ~100–170 distinct experts per layer over both devices (41 rows × top-6
= 246 routes). The real count was not recorded in the profile.

### Where the 852 frees per step come from

At 404k the expert cache sits at its 1 GiB headroom. `capacity()` runs for each device that routes
experts in a layer (two per layer unless `DS4_LAZY_CAPACITY=1` skips miss-free layers). It measures
free memory, and when free < headroom + one slot, `Pool::reclaim` pops idle transients from the
pool's LIFO end until the shortfall is covered (~21 buffers). Each pop drops the `Allocation`, so
`ds_free` runs once per buffer. Then `reclaim_rank_headroom` measures again. 120 `cudaMemGetInfo`
per step = 80 `capacity()` calls + ~40 re-measures, so about one reclaim of ~21 buffers per layer
at 404k and ~35 reclaims of ~14 buffers at 25k.

Each `ds_free` (`DS4_FREE_ALL_DEVICES=1`, two GPUs) runs `join_readers`: for each of the 14
registered streams on both GPUs (2 legacy + 12 side, copy and stage streams) it sets the source
device, records the stream's tail event, sets the owner device and makes the retire stream wait on
it. Then it creates and records a `done` event, queues `{ptr, done}` and queries every queued
fence, issuing `cudaFree` for those that completed. That is ~32 traced calls plus ~29 untraced
`cudaSetDevice` calls per buffer before the `cudaFree` itself.

## What was implemented

| Change | Flag (default) | Files | Behaviour |
|---|---|---|---|
| **Batched reclaim retirement**: `Pool::reclaim` (and `trim`) collect their victims and retire them through `ds_free_batch`, one `join_readers` fence and one `done` event per batch. `DeferredFree` gains `more` (further pointers freed with `ptr` when the fence completes). Fallback to per-pointer `ds_free` for a single buffer, `DS4_ASYNC_TRANSIENTS=1`, `DS4_FREE_ALL_DEVICES` unset or more than two GPUs. Fence-failure recovery is the same as `ds_free`'s (drain every device, then free) | `DS4_FREE_BATCH=1` (off); `DS4_FREE_BATCH_SPIN_US` (15) | `native/dense.cu` (`ds_free_batch`, collector), `src/runtime.rs` (`free_batch`, `release_cached_mode`, `reclaim_mode`, `dev_free_batch`) | Same victims in the same order (unit test). Same `cudaFree` count. ~30 fewer API calls per freed buffer. See "Timing of the frees" |
| **`KeyHasher`** for the expert cache's `slots` map and `pinned` set (rustc `FxHasher` step, not SipHash) | none (pure refactor) | `src/moe.rs` (`KeyMap`, `KeySet`) | Only the iteration order of these two collections changes (std's was randomized per process). Every iteration site counts, frees all, or compares with a table (`verify_slot_table`, `Drop`, `report_pass`, a tp2 test). Eviction follows `eviction_order`, a `BTreeSet`, which is unchanged |
| **Batched slot-table updates**: inside the per-device acquire block of `forward_resident`, `mirror_slot` queues `(index, value)` and `end_table_batch` launches `slot_table_set_many` (≤30 updates per launch, applied in order by one thread) before the build reads the table. The block is wrapped so the queue is flushed on every exit, including errors. A failed launch is retried once with every update. A second failure terminates the worker (`ds_fatal_exit`, release trace dumped, like a failed allocator retirement): the queued updates belong to host-map changes and slot frees that already happened, so carrying on would leave the device table pointing at freed slots | `DS4_SLOT_TABLE_BATCH=1` (off) | `native/moe.cu`, `native/dense.cu` (`ds_fatal_exit`), `src/moe.rs` (`begin/end_table_batch`, `table_update`, `table_set_many`) | Identical table contents at build time. Deferring the `slot := 0` write past the evicted slot's free is safe: nothing reads the table between the acquires and the flush (uploads only), and the slot's memory is fenced by its own retirement, not by the table write |
| `rt.weights.clone()` hoisted out of the per-expert acquire loop | none (pure refactor) | `src/moe.rs` | One `Arc` clone per device per layer |

Two differences on the default (flags off) path, both harmless: (1) when `capacity()` or an
acquire fails in `forward_resident`, the current device is now set back to `primary_id` before the
error returns (before, only the capacity-exceeded error restored it; an acquire error returned with
the peer selected). Only error paths change, and both end the step. (2) The `Arc<Weights>` clone is
taken once per device per layer instead of once per acquired expert (same pointer, no other
effect).

Not implemented, and why:

- **Skipping `cudaMemGetInfo` when accounting proves room**: the cache cannot prove room without the
  driver's number. Frees issued by the deferred collector and the slot pool's stream-ordered
  `cudaFreeAsync` change it between calls, and `capacity` feeds the eviction loop. Any shortcut
  changes residency. The lossless form of "make the miss-layer `capacity()` cheaper" is the
  batched reclaim above, which shrinks the expensive part of that call (~21 fences).
- **O(1) LFU with a lazily sorted order**: with pinned keys out of the order (round 36) and the
  faster hasher, a hit costs 38–52 ns in the microbenchmark, ~0.2–0.3 ms per step. An O(1) order
  (frequency buckets) would save at most that, and it needs a new tie-breaking proof. Not worth it.
- **Direct-indexed `[layer][expert]` slot arrays**: the key space allows it (15,744 expert keys
  × 3 formats). After the hasher change a lookup is a few ns, and `slots` has ~100 use sites
  including the tp2 path. The hasher gets nearly all of the gain with a two-line type change.
- **Event pooling for `done` events**: subsumed by batching (one event per reclaim).
- **Moving the deferred `cudaFree` calls into the route-wait window** (`res_wait`, 17.6 ms per step
  of host waiting on the router): this could hide the 14.2 ms of `cudaFree`, but the re-measure
  after a reclaim would see less free memory and evict slots. That is a residency change, and the
  decode arena (lever 1) removes the frees instead.

### Timing of the frees (`DS4_FREE_BATCH`, the only residency-relevant detail)

The per-buffer path checks fence *i* while retiring buffer *i+1*, a few microseconds later. Once
the fenced streams are idle, most of a reclaim's buffers are freed before `reclaim_rank_headroom`
re-measures. A batch has a single fence, recorded after all pops. Queried at once, it would almost
never be complete, all ~21 frees would slip to a later collect, and the re-measure would report
less free memory. `capacity` would then evict slots that the per-buffer path keeps. To avoid that,
`ds_free_batch` polls its fence (`cudaEventQuery` every ~4 µs) for up to
`DS4_FREE_BATCH_SPIN_US` × N µs, which is about the host time the per-buffer path spent, before
queueing the batch. If the fenced work finishes within that window, all N buffers are freed before
the re-measure: at least as many as on the per-buffer path.

The poll runs only when the caller re-measures free memory next: `Pool::reclaim`, which serves
`reclaim_rank_headroom` (`capacity()`) and `reserve_storage`. The allocation-pressure pass uses
`reclaim_no_wait`, because it drains every device and force-collects every deferred free before it
measures. The trim never polls. The window is `DS4_FREE_BATCH_SPIN_US` (default 15) µs per
reclaimed buffer, with a query every ~4 µs: at most ~80 `cudaEventQuery` calls for a 21-buffer
reclaim. That is still far fewer than the ~650 calls it replaces, but it adds up to ~3k calls per
step in the worst case, where every reclaim times out.

**Residency caveat.** When the fenced streams stay busy past the window (a long queued kernel or
copy on any registered stream of either GPU), the batch is left to the collector, and the
re-measure sees fewer frees than the per-buffer path would have: that path keeps checking older
fences as it retires each later buffer, so it can catch a fence that completes mid-loop. `capacity`
can then compute a smaller capacity and evict more slots than the control. Outputs are not
affected: in production (CPU experts off) residency only decides where an expert's weights are read
from, and every expert is computed from the same weights. Fetch counts can rise, which is why the
A/B compares `decode_expert_fills` and the OOM-retry lines and has a longer-window fallback arm. The
poll takes no lock. The Rust pool mutex is held during it, as during the per-buffer loop.

## Tests (CPU, `CUDA_VISIBLE_DEVICES=`)

- `runtime::tests::batched_reclaim_frees_the_same_buffers_behind_one_fence` (fake CUDA allocator):
  per-buffer and batched reclaim of identical pools free the same buffers, in the same pool order
  (`[5, 4, 3]`), return the same bytes and leave the same pool. The batched reclaim uses one fence,
  a measured reclaim asks for the fence poll and a pressure reclaim (`wait = false`) does not, a
  single victim takes the per-buffer path, and trim frees the rest.
- `moe::tests::lfu_eviction_sequence_matches_reference_model`: 3,000 decode-like groups (hits, misses
  with eviction at a 48-slot capacity under group protection, 12 pinned keys, rank-shard siblings
  sharing the expert's count with `recipe-prefill`) against an independent model: the victim is the
  evictable resident key with the smallest (count, stamp, key) whose stamp predates the group. It
  checks every hit/miss and slot, every victim and its slot (>500 evictions), and the final map.
  The committed test runs only with the new hasher; it does not swap hashers itself. Because the
  model is independent of any map type, it pins the eviction choices to the LFU definition. I also
  ran it once by hand with the `KeyBuild` alias temporarily set back to std's `RandomState` (not
  committed), and it passed.
- `moe::tests::slot_table_batch_launches_queued_updates_in_order` (fake launch hook
  `fake_table`): off by default; nothing launches until the flush; the flush launches exactly the
  queued updates in order; an empty batch launches nothing.
- `moe::tests::slot_table_batch_retries_a_failed_launch_once`: the first launch fails, the retry
  carries every update and the queue is empty afterwards.
- `moe::tests::slot_table_batch_second_failure_is_fatal`: two failed launches reach the fatal
  path (a panic under test, `ds_fatal_exit` in the server) instead of returning.
- `moe::tests::acquire_host_bench` (ignored; the measurement above): `BENCH_PINNED`,
  `BENCH_EVICTABLE`. SipHash: 157 / 151 / 186 ns per hit (4000/1200, 5000/300, 2000/3000 pinned /
  evictable); `KeyHasher`: 37 / 39 / 47 ns (repeat runs 38–52).

## GPU validation plan (not run; GPUs 1 and 2 were in use by another agent)

**Ignored CUDA unit tests first** (GPU agent, inference GPUs idle, no server running):

```bash
cd /tmp/ds4-acquire-host
export CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff
# ds_free_batch: no buffer of a batched reclaim is freed while a registered side
# stream of the peer GPU still reads one of them; all are freed after it finishes.
DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_batched_reclaim_waits_for_peer_side_stream -- --ignored --nocapture
# DS4_SLOT_TABLE_BATCH: after a batched layer with three evictions and three
# uploads (one into an evicted address) the device table matches the host map
# (0 mismatches), and before the flush it did not.
DS4_GPU_SLOT_TABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  cuda_slot_table_batch_matches_host_map -- --ignored --nocapture
# Regression: the existing peer-side-stream scratch and arena tests still pass.
DS4_FREE_ALL_DEVICES=1 DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
  peer_side_stream_reads -- --ignored --nocapture
```

The first test reads `ds_free_deferred_pending` (a native diagnostic counting pointers waiting in
the deferred-free queue) 50 times over ~50 ms while the peer stream is held. It requires the count
to stay at baseline + 4 throughout, then to drain once the stream is released, and the peer's copy
of the read buffer to be intact.

**Server A/B:**

Image from this branch, harness `production.env`, `NO_RESTORE=1`, `DS4_STEP_TIMING=1` in every arm,
GPUs at 600 W, core dumps on as in the alloc-flags session. Same fixture and order as
[alloc-flags-coding](../benchmarks/reports/alloc-flags-coding-20261205.md): cold coding prime
(`six_streams.py --seed 26611502719397 --input 404000 --output 128`), then `long_decode.py --histories
results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 6`, then the
25k C6 check (`edit_scaling.py --clients 6 --waves 5 --vary 7`).

1. **Identity first** (one boot, flags off): this branch's binary with all three flags unset must
   match the arena branch's control (coding rows `330a1176 61e41661 206acbcb c9d782ad 5030dfb0
   185f7089`, 25k rows `ef32e79f …`). The `KeyHasher` change is the only default-on difference
   (plus the error-path device restore and the hoisted clone, see above).
2. **A/B/A, coding 404k**: C (flags off) / X (`DS4_FREE_BATCH=1 DS4_SLOT_TABLE_BATCH=1`) / C, twice,
   then X again with `DS4_LAZY_CAPACITY=1` against a lazy-only control, because lazy capacity is
   the pending promotion and removes ~35 % of the reclaims this targets.
   - **Bit-identical outputs**: every wave's `rows[*].sha256` equals the control's (42/42), and the
     prime histories are byte-identical.
   - **Same fetch counts**: `decode_expert_fills` (`/metrics` `decode_arena`, reported whenever `DS4_DECODE_ARENA`
     is set, so set `DS4_DECODE_ARENA=0` in every arm; or `DS4_MOE_STATS=1` uploads per pass on a
     separate short run) and the server log's `MoE allocation OOM … recovery=retry` count within the
     controls' run-to-run range. A rise in uploads under `DS4_FREE_BATCH` means the spin window was
     too short: retry with `DS4_FREE_BATCH_SPIN_US=30`.
   - **Timer**: `step-timing` host forward ms per step. Expected drop ~5–8 ms at 404k
     (80.5 → ~73–75 without lazy capacity; ~3–5 ms on top of lazy's 74.2). Draft ms is unchanged.
   - Free-VRAM minima per phase (`vram_phases.py`) not lower than the controls.
3. **25k C6**: the same arms; expected host-forward drop ~2–5 ms (fewer, smaller reclaims).
4. **Attribution check** (one light-trace boot per arm, `nsys-light.yml` with `DS4_NVTX=1`):
   `range_api.py` on `res_acquire`. Expected per step at 404k: event records 12,799 → ~600,
   stream waits 11,946 → ~560, create/destroy 853/852 → ~40, queries 920 → ~80 plus fence polls
   (≤80 per reclaim, typically a few);
   `cudaFree` and `cudaMemGetInfo` counts unchanged (852, 120); `cudaLaunchKernel` 136 → ~100;
   `res_acquire` 43.3 → ~20–25 ms traced, its host code 12.0 → ~2–4 ms. If the `res_acquire`
   host code does not fall with the call count, the per-call reading of the profile is wrong and
   the remaining Rust work needs a CPU profile (perf is blocked here, `perf_event_paranoid=4`).
5. Fault gate before any promotion: cold 400k needle, `mixed.sh`, the Pi replay and the cold
   six-client burst (the retirement path is the one tied to past Xid 31s). The fence semantics are
   unchanged, but it is allocator lifetime code.

## Estimated savings (untraced; estimates, not measurements)

| Change | 404k coding | 25k C6 | Notes |
|---|---:|---:|---|
| `DS4_FREE_BATCH` | 4–7 ms | 2–4 ms | ~26k fewer traced calls + ~23k `cudaSetDevice` per step at 404k. At an untraced ~0.25 µs per record/wait that is ~6–7 ms, minus the fence polls (~40 × 5–20 µs). With `DS4_LAZY_CAPACITY=1` about two thirds of that. With a working decode arena (lever 1) most reclaims, and with them most of this saving, disappear. **Not additive with lever 1** |
| `KeyHasher` | 0.4–0.8 ms | 0.5–1 ms | 4–7k hits per step × ~110 ns, more with cold caches |
| `DS4_SLOT_TABLE_BATCH` | ~0.1 ms | <0.05 ms | ~30 fewer launches per step at 404k |
| **Total** | **~5–8 ms** | **~3–5 ms** | Against ~101 ms per step. Removing host time can expose GPU dependency waits (4.5 ms per step today) |

The traced `cudaFree` (14.2 ms) and `cudaMemGetInfo` (3.6 ms) inside `res_acquire` remain. They
belong to lever 1 (decode arena) and lazy capacity, not to this lever.
