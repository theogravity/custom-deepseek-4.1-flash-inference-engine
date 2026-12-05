# Decode scratch arena (`DS4_DECODE_ARENA`, 2026-12-05)

TODO item 1, step 3: stop the per-layer reclaim/re-allocate churn on the decode step. Branch
`experiment/decode-arena`. **Status: built and unit-tested on the CPU; not yet run on a GPU.**
The flag defaults to off, and with it off the binary behaves as before (see "Default-off
identity" below).

## Problem (from the 404k coding profile)

[Profile](../benchmarks/reports/profile-coding-404k-20261205.md), light trace, per 404k coding step
(~41 verified rows, six sessions):

- 852 `cudaFree` (14.2 ms; 15.0 ms of both-GPUs-idle windows),
- 490 `cudaMalloc` in the attention range (11.0 ms),
- ~12.7 ms of event record/wait/query/create/destroy in `res_acquire`,
- 120 `cudaMemGetInfo` (3.6 ms).

Mechanism: the expert cache runs at its headroom edge (`DS4_MOE_CACHE_GIB=80`, 1 GiB headroom).
Every layer's `capacity()` calls `reclaim_rank_headroom`, which frees idle pooled transients
(about 21 per layer) to make room for expert slots. The next layer's attention allocates about 12
of them again. In production (`DS4_FREE_ALL_DEVICES=1`) each plain free is also deferred behind a
`join_readers` fence: one `cudaStreamWaitEvent` per registered stream on both GPUs, plus event
create, record, query and destroy. That is where the event bookkeeping comes from.

What the history rules out (ledger, rounds 34–41):

| Tried | What it did | Why it failed |
|---|---|---|
| `DS4_FULL_RECLAIM=0` | Decode full slots stop reclaiming pooled transients | The pool kept the 400k primes' prompt-sized buffers; the expert cache thrashed (59.8 vs 166 tok/s) |
| `DS4_RECLAIM_MIN_MIB=32 / 128` | Never reclaim idle buffers below n MiB | 32: flat (404k indexer and score transients are larger than 32 MiB). 128: kept prompt leftovers, expert thrash (−20 %) |
| `DS4_RECLAIM_LARGE_FIRST=1` | Reclaim the largest idle buffers first | Flat; the churn was absorbed by the host lead on essays |
| `DS4_LAZY_CAPACITY=1` | Skip `capacity()` when a layer's experts are all resident | Flat (+1 %) on essays |
| `DS4_POOL_CLASSES=1/2` | Size-class transients | Flat on decode; classes everywhere cost fresh 196k prompts 6 % |
| `DS4_ASYNC_TRANSIENTS=1` | `cudaMallocAsync` transients, frees fenced only after the legacy streams | CUDA 700 / Xid 31: a side-stream reader could still use a reissued buffer. Rolled back (round 41) |
| `DS4_RESERVE_ON_FAIL=1` | Try the allocation before reserving | Kept (production) |

Two lessons follow. Selecting buffers by *size* fails: it either keeps prompt leftovers or misses
the large decode transients. Weakening the *reuse fence* is unsafe. The arena therefore selects by
*origin* (allocated during a decode step, capped at decode size) and keeps the strongest reuse
fence the engine has.

## Allocation sites on the decode step

Production decode path:

- `DS4_GROUP_ATTN/ROT/WIN=1`, fast sparse attention, `DS4_DECODE_INDEX_MMA=1`, `DS4_DECODE_TP=0`
- `DS4_TP_DENSE=1` (tensor-parallel dense projections)
- `DS4_GPU_DISPATCH=1` resident MoE with the staged peer path
- `DS4_DECODE_DEVICE_PAIRS=1`

Notation for the table:

- R: verified rows in the step (about 41 at 404k, about 63 at 25k); r: one session's rows (R/S
  for S sessions).
- W = C / ratio: the compressed width of a session at context C (404k / 4 ≈ 101k on ratio-4
  layers).
- HIDDEN = DIM_model = 5120; attention DIM = 512; HEADS = 64; K = 6 routed experts per token.

The table lists every `Runtime::buffer` reached per layer. All but the excluded rows are now
arena-eligible. "Readers" lists the streams that touch the buffer.

| Site (file:line on the branch) | Elements | Per | Readers / writers | Arena |
|---|---|---|---|---|
| `residual.rs:366` `prepare` input (attn and ffn) | R·5120 | 2 × layer | owner main; TP-dense: peer transfer stream copies it as projection input (`ds_tp_project`), joined back into the owner main stream through `output_ready` before the call returns | yes |
| `residual.rs:431–432` `expand_prepare` input, `h_inv` | R·5120, R | layer (fused residual) | owner main | yes |
| `residual.rs:192–193` hc projection parts/out (BF16 streams) or `linear_dev` (`runtime.rs:1940`) | ~R·24 | 2 × layer | owner main | yes |
| `runtime.rs:1940` `linear_dev` output: `wq_a` R·1280, `wq_b` R·32768, `wkv` R·512, `wo_a` R·8192, `wo_b` R·5120, router `gate` R·256, shared `w1/w3/w2` R·2048/R·2048/R·5120 | as listed | ~10 × layer | owner main. Split matrices: the peer reads `x` on its transfer stream and the owner's `interleave` writes `out`; the owner main stream waits for the peer (`output_ready`) inside the call | yes |
| `attention.rs:2418` `o` | R·32768 | layer | owner main | yes |
| `attention.rs:2446` `freqs` (`to_device`) | R·64 | layer | owner main (H2D on `ds_stream()`) | yes |
| `attention.rs:2463` `packed` windows | R·256 | layer | owner main | yes |
| `attention.rs:2550, 2584` `FastTok` descriptors, window-row table (`to_device`) | ~S·16, ~2·S | layer | owner main | yes |
| `attention.rs:3280` `current` (per span) | r·256 | S × layer | owner main | yes |
| `attention.rs:1510, 1519` compressor `wkv`/`wgate` (`linear_dev`) | r·512 each | S × compressed layer | owner main; kept as `SharedDev` pending rows across steps (owner main only) | yes |
| `attention.rs:1620` pooled pairs | pairs·512 | S × compressed layer | owner main | yes |
| `attention.rs:1643–1644` pending rows after a prompt (`to_device`) | 512 | rare | owner main | yes |
| `attention.rs:1683, 1692` indexer keys, freqs | pairs·128, pairs·64 | S × compressed layer | owner main | yes |
| `attention.rs:1852, 1861` index queries / weights | r·4096, r·32 | S × indexed layer | owner main | yes |
| `attention.rs:2108` `device_select` workspace | `ds4_attn_scan_bytes(W, r)`: scores r·W plus top-k temp, **several MiB per session at 404k** | S × indexed layer | owner main (peer index scan only for ≥ 2 tiles, i.e. prompts) | yes |
| `moe.rs:5553` `weighted` | R·6·5120 | layer | owner main (`scatter_peer` writes it on the owner stream) | yes |
| `moe.rs:5704` packed routes | R·12 | layer | owner main; host read-back through the pinned router mirror | yes |
| `moe.rs:6083` `y16` | R·2560 | layer (fused, BF16 y) | owner main | yes |
| `moe.rs:3839, 4058, 4343, 5813` **peer-collect `compact`** | rows·5120 | layer | **written by the peer's copy engine** (`peer_collect_copy`); `retired_collect` keeps it alive until the next router read | **no** (`pooled_buffer`) |
| `moe.rs:5344, 5346, 5484` two-home exchange `w`, `x`, `recv` (`DS4_HOMES=2`) | rows·K·5120 | layer | both homes | **no** (`pooled_buffer`) |
| `runtime.rs` `buffer_on(peer)`, `on_device(peer)` (head-parallel prefill, `DS4_DECODE_TP`) | — | — | other device / link | **no** (bypass when the device changes) |
| `runtime.rs` `vector_ptr` cached vectors | — | once | process lifetime | **no** (bypass) |
| `batch.rs:774, 931` features R·15360, selected rows·5120; `runtime.rs` sampling temp/ids | as listed | step | owner main | yes |
| `draft.rs:134`, `draft_attention.rs:239, 315`, drafter `linear_dev`, drafter MoE | drafter shapes | drafted positions | owner main | yes (the `ring` is per session and long-lived, see "Arena residents") |

Persistent session storage that is not per-step (attention windows, compressed sources,
`GpuBuffer` rings, `attention_scratch`, MoE `ensure_scratch`, descriptors, dense `Context`) is not
pooled today and is not affected. None of it is allocated per step: those buffers only grow.

**Counts.** An indexed (ratio-4) layer at six sessions allocates about 20 layer-wide buffers, plus
about 8 per session. That matches the profile's ~21 frees and ~12 attention allocations per layer
once pool hits are subtracted.

## Design

### Allocator

- **Free list, not bump.** Each device's `Pool` gets a `DecodeArena` (`src/decode_arena.rs`),
  under the same mutex and the same reader epoch. A buffer handed out from the arena is a normal
  `Dev` with `arena: true`. Dropping it returns the allocation to the arena's free list. A bump
  allocator with a per-step or per-layer reset was rejected: decode `Dev` lifetimes are not
  step-scoped. Compressor pending rows (`SharedDev`), the drafter's window ring, `Target.features`
  and logits outlive the layer or the step that allocated them. A reset would then need every
  such site audited, and a single missed one is a use-after-reset.
- **Size classes.** Up to 16k elements, requests round up to 256-element (1 KiB) multiples. Above
  that they use the pool's 2^(1/4) classes (`class_capacity`, at most 19 % slack, 256-element
  multiples). A free buffer serves a request when `len <= capacity <= 1.5 × class(len)`, best fit
  first. Decode shapes change every step (verified rows, contexts, compressed pairs), so exact
  sizes would rarely match.
- **Growth and cap.**
  - Hit: an idle buffer whose readers have retired (`arena_hits`).
  - Miss: if `owned + class <= DS4_DECODE_ARENA_MIB` (default 512 MiB per device), allocate a new
    arena buffer through the ordinary plain-scratch path (`arena_grows`).
  - Over the cap: the request takes today's pooled path, so it is served and never fails the
    step (`arena_fallbacks`; `DS4_ALLOC_TRACE` tags it `[arena-fallback]`).
  - The high-water mark is logged in 32 MiB steps (`decode arena: device=… high_water_bytes=…`)
    and exported per device.
- **Scope.** `Model::step_batch` sets `Runtime::set_decode_arena_scope(true)` before drafting and
  clears it after the last decode group. Prompt chunks run before that in the same step and are
  not in scope; `buffer` also requires `!target_prefill`. Prompt transients therefore keep
  today's pooled behaviour, and the arena never holds a prompt-sized buffer.
- **Bypass.** `Runtime::pooled_buffer(len)` (MoE peer-collect destinations and two-home exchange
  buffers), `buffer_on`/`on_device` to a different device, and `vector_ptr`'s process-lifetime
  cache all take the pooled path even in scope.

### Reuse rule and lifetime safety

Every returned arena buffer gets `generation = epoch.retire()` and is reissued only after the
pool's scratch epoch has advanced past it. The epoch advances when a `ScratchFence` snapshot
(`ds_scratch_snapshot` → `join_readers`) completes. That snapshot makes a retire stream wait for:

- the legacy stream of **both** GPUs,
- every registered reader stream on both GPUs: prompt staging, `DS4_STAGE_STREAM`, peer transfer
  (`ds_create_stream`), the upload and promote streams.

The arena applies this fence **regardless of `DS4_FREE_ALL_DEVICES`**: without that flag the pool
reuses immediately, but the arena does not.

The safety argument:

1. A `Dev` is dropped only after the host has queued every use of it. The engine never queues
   work on a buffer after dropping it; that invariant already protects today's pool.
2. The snapshot is recorded after the drop. It completes only when everything queued on any
   tracked stream of either GPU at that moment has finished, which includes every reader and
   writer of the buffer.
3. The next user of the buffer receives it only after that completion has been observed on the
   host (`cudaEventQuery`). Its work is therefore ordered after all earlier uses, whichever
   stream or GPU those ran on.

This is the reuse rule that every pooled buffer follows in production today, and the one the
round-61 and 2026-12-04 lifetime audits validated. The arena does not weaken it anywhere. It adds
the property that arena buffers are never `cudaFree`d during decode, which removes the hazard class
the Xid investigation spent most time on: frees and their fences.

The spec proposed a simpler rule: same-device main-stream reuse with no fence, excluding anything
a side stream or the peer may read. The arena keeps the fence and *also* applies that rule's
exclusions:

- peer-collect destinations, written by the peer's copy engine;
- two-home exchange buffers;
- any buffer on the other device;
- cached vectors.

Every remaining arena site is touched only by its device's main stream. The single exception is
the TP-dense projection input, which the peer reads on its transfer stream and which is joined
back into the owner main stream inside `ds_tp_project`. A fence-free variant (reuse ordered only by
the main stream) would save the remaining snapshot calls and shrink the arena. It is left as a
follow-up (`DS4_DECODE_ARENA=2`) for after this version is validated, because it depends on that
per-site audit being complete.

The fault history does not implicate scratch reuse. The release trace put the Xid 31 address
outside every engine allocation and every mapping of the process: a bad pointer value, not a
use-after-free. The arena is still kept to the strongest existing rule.

### Accounting with the expert cache

- An arena buffer is allocated once, through the same path as a pooled miss: `buffer_new_plain` →
  `reserve_transient` unless `DS4_RESERVE_ON_FAIL=1` tries the allocation first, then
  `new_plain_scratch`, with the large-scratch preflight and the Reservation/Physical OOM recovery.
  At that moment the bytes come out of free VRAM, by evicting expert slots or reclaiming idle
  *pooled* transients if needed. After that they are used VRAM: `capacity()` measures
  `cudaMemGetInfo` free plus resident slots, so arena bytes are never counted as available. They
  are never in `Pool::idle`, so `reclaim` (from `capacity()` and `reserve_storage`), `trim`
  (post-prompt, warm-up), `trim_scratch_checked` and the preflight's `reclaim_drained_plain`
  cannot free them.
- The arena is excluded from the pool's `DS4_TRANSIENT_POOL_MIB` limit and has its own cap.
- Once the prompt leftovers in the pool have been reclaimed (first decode layers after a prime),
  the arena's working set is fixed. `capacity()` then finds nothing idle to reclaim, and a
  shortfall evicts an LFU expert slot instead, which is the intent of `DS4_FULL_RECLAIM=0` without
  the prompt-leftover failure.
- Last resort: `release_pressure` (malloc OOM recovery) frees the arena's *idle* buffers only after
  it runs out of evictable expert slots. Those frees go through `ds_free`, behind the same
  all-stream fence (`arena_released_buffers`).
- `Dev::release()` (session storage released directly) on an arena buffer returns its bytes to the
  cap.

### Interactions

| Setting | Interaction |
|---|---|
| `DS4_RESERVE_ON_FAIL=1` (prod) | Arena growth tries the allocation first, as pooled misses do; OOM enters the same recovery |
| `DS4_SCRATCH_PREFLIGHT=1` (prod) | Arena growth ≥ 256 MiB would be preflighted as plain scratch is; decode buffers are far smaller |
| `DS4_FREE_ALL_DEVICES=1` (prod) | Pool fencing is on anyway. The arena fences in either setting |
| `DS4_ASYNC_TRANSIENTS=1` | Arena disabled (logged): stream-ordered transients retire through their own CUDA pool |
| `DS4_POOL_CLASSES` | Applies to the pooled path only; the arena has its own classes |
| `DS4_FULL_RECLAIM`, `DS4_RECLAIM_*`, `DS4_LAZY_CAPACITY`, `DS4_POOL_TRIM` | Unchanged; they act on `Pool::idle`, which no longer holds decode transients |
| `DS4_ALLOC_TRACE=1` | Still a histogram of allocating call sites; arena growth is tagged `[arena-grow]`, over-cap pooled misses `[arena-fallback]` |
| `DS4_BUFFER_FILL` | Applies to arena buffers too |
| `DS4_HOMES=2` | Lanes are in scope; their exchange buffers are pooled |

### Arena residents

A few decode allocations live longer than a step:

- compressor pending rows: `SharedDev` keeps the span's whole `wkv`/`wgate` projections
  (r·512 floats each) per compressed layer per session until the next step replaces them, a few
  MiB in total at six sessions;
- the drafter's window ring: 128·256 floats ≈ 128 KiB per session, allocated at the first observe
  in scope.

They stay in the arena until dropped and count against the cap. That is a few MiB at most, but
the counters expose it if it grows.

### Default-off identity

With `DS4_DECODE_ARENA` unset or 0:

- `arena_enabled` is false, so `set_decode_arena_scope` never sets `Runtime::arena_scope`; it only
  stores the process-wide flag that gates the `decode_expert_fills` counter (one relaxed atomic
  store per step, plus one relaxed load per expert fill). `buffer` never takes the arena branch,
  every `Dev` has `arena: false`, and `Dev::drop` follows the old code.
- `pooled_buffer`, `buffer_on`, `on_device` and `vector_ptr` only toggle a bypass flag, which is
  read only by the arena branch.
- `alloc_trace` keys are unchanged (empty tag).
- `/metrics` omits `decode_arena` unless the variable is set.
- `release_pressure` takes one extra pool lock and calls `release_arena_idle` once it has no slot
  left to evict. That frees nothing (the arena is empty), so the pass then breaks exactly as
  before.

No kernel, kernel argument or launch order changes. Arena buffers can be larger than requested
(≤ 1.5 × the class), which the pool's own fit rule (≤ +25 %) already allows. Outputs should
therefore be bit-identical with the flag on as well. That claim is an expectation that the GPU
validation below must confirm.

## Metrics

`/metrics` → `decode_arena` (present when `DS4_DECODE_ARENA` is set, so both A/B arms report it):

- `arena_bytes`, `arena_high_water`: sums over devices.
- `arena_hits`, `arena_grows`, `arena_fallbacks`, `arena_released_buffers`.
- `decode_expert_fills`: full expert slots filled by host upload or peer copy while a decode step
  is in scope. This is the expert-miss counter for the "must not raise misses" check; it is
  counted in the off arm too, as long as the variable is set to 0.
- `devices[]`: `{device, arena_bytes, arena_high_water, arena_limit}`.

## Expected savings

Against the profile's 404k coding step (~101 ms untraced, 116.9 ms light trace):

| Removed or reduced | Profile (traced) | Expected with the arena |
|---|---|---|
| `cudaFree` from reclaim | 852 per step, 14.2 ms (15.0 in idle windows) | ≈ 0 once warm; remaining frees are peer-collect `compact` buffers (~1 per layer) and fallbacks |
| `cudaMalloc` in attention | 490 per step, 11.0 ms (1.6 in idle windows) | ≈ 0 once the arena has grown; growth happens in the first decode steps after boot or a shape increase |
| Per-free fence bookkeeping (`join_readers` + event create/record/query/destroy) | most of ~12.7 ms | One snapshot per ≥ 16 returns (≈ 1–2 per layer), not one per free |
| `cudaMemGetInfo` | 120 per step | −40 or more: `reclaim_rank_headroom` re-measures only after it reclaimed something, and decode leaves nothing to reclaim |

Expected **15–22 ms per 404k step traced** (the profile's lever-1 estimate), probably 10–18 ms
untraced: +10–22 % tok/s at 404k and 8–12 ms at 25k.

Risks that could cancel the gain:

1. The arena takes the "floating" room that misses used to borrow (≈ arena high water per GPU,
   expected 100–300 MiB ≈ 8–23 expert slots out of ~6,000). `decode_expert_fills` must not rise
   enough to cancel the gain (29.9 fetches per step today).
2. Removing host time can expose GPU dependency waits (4.5 ms per step today).
3. The five allocator-only cuts were flat on *essays* (rounds 34–36), where the bottleneck mix was
   different. The coding fixture is the target.

## GPU validation plan

(For the agent that owns GPUs 1 and 2; nothing was run on a GPU for this change.)

Setup:

1. Build an image from `experiment/decode-arena` (production Dockerfile). Use the harness with
   `production.env`, `NO_RESTORE=1`, 600 W per GPU, `DS4_STEP_TIMING=1`. The harness passes
   `DS4_DECODE_ARENA` and `DS4_DECODE_ARENA_MIB` through (`gen_override.py`).
2. Set the cap from the sizing run (next section); if it has not reported, use the default
   512 MiB.

**A/B/A on the 404k coding fixture**, one session, fresh prefix tier per arm. Arms are
A1 `DS4_DECODE_ARENA=0`, B `DS4_DECODE_ARENA=1`, A2 `DS4_DECODE_ARENA=0`, using
`benchmarks/results/agents/vllm-gap-coding-20261205/arm.sh native-coding <label> DS4_DECODE_ARENA=…`
with `DS4_BENCH_OUT` pointed at a new directory:

1. Prime with `six_streams.py --seed 26611502719397 --input 404000 --output 128`.
2. Run `long_decode.py --histories benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
   --clients 6 --output 768 --rounds 6`.

Gates:

- **Bit identity:** every wave's output hashes in B equal A1, and equal the gap report's
  `native-A1-coding.jsonl` hashes for the same histories. Any difference is a lifetime bug: stop,
  then rerun B with `DS4_BUFFER_FILL=nan` to localise it.
- **Speed:** median upstream tok/s, and per-pass forward ms from `step-timing`, for B against the
  mean of A1 and A2. Expect +10 % or more; reject on a regression.
- **Expert misses:** `decode_expert_fills` per committed token in B ≤ A × 1.1. Cross-check with
  `DS4_MOE_STATS=1` `expert_uploads` on one wave if it is close.
- **Arena behaviour:**
  - `arena_fallbacks` ≈ 0 after the first wave, and `arena_hits` ≫ `arena_grows`;
  - `arena_high_water` per device under the cap;
  - the server log shows no `decode_arena_released_bytes` line in steady state.
- **VRAM minima:** from the `.vram` sampler; B's minimum free must stay ≥ the 1 GiB headroom
  floor less 100 MiB of A's minimum. No `MoE allocation OOM … recovery=exhausted`.
- **Faults:** Xid count before/after unchanged, no CUDA error, no `Could not retire`.

Further checks:

- **25k C6 check:** `edit_scaling.py --clients 6 --waves 6 --vary 7`, A/B/A in the same session.
  Hashes identical, tok/s ≥ A, fills not up.
- **400k essay check:** `long_ctx.sh` (`WAVES=3`, `arm.sh native-essay`), A/B. Hashes identical,
  tok/s not lower: this is where allocator cuts were flat before. Also run the 400k needle gate
  once on B.
- **Optional profile:** one light nsys capture of B on the coding fixture (`nsys-light.yml`). Check
  that `cudaFree` and `cudaMalloc` per step dropped to near zero, and look at what fills the
  freed idle windows.

## What the sizing run should set

The concurrent `DS4_ALLOC_TRACE=1` run on the coding fixture reports, per call site (top 15 every
20 s), allocation counts and the largest element count. Use it to:

1. **Confirm the site table.** The top sites should be the attention projections and `o`,
   `device_select` workspaces, the residual inputs and MoE `weighted`. A large site that is
   missing from the table needs classifying before B runs: owner-main only, or does it need
   `pooled_buffer`?
2. **Set `DS4_DECODE_ARENA_MIB`.** The arena must hold the transients alive within the reuse
   window. A returned buffer waits for a snapshot recorded after its return; with the host at most
   about one layer ahead (`res_wait`), that window is roughly two to three layers of transients.
   - Lower bound: sum, over one indexed layer, of the per-site max elements × 4 B (the six
     `device_select` workspaces dominate at 404k), times 3, times 1.2 for class slack.
   - My estimate from the shapes above: ~20 MB layer-wide plus ~30–40 MB of index workspaces per
     indexed layer at 404k × 6, giving **~150–250 MiB per device**. The 512 MiB default should
     have headroom.
   - If the trace's numbers put the window above ~400 MiB, raise the cap to 768–1024.
   - If they put it below 128 MiB, a smaller cap returns room to the expert cache: set it to
     ~1.5 × the measured window.
3. **After B's first run, set the cap from the measurement.** Use the exported `arena_high_water`
   per device × 1.25, rounded up to 64 MiB, provided `arena_fallbacks` stayed 0.

## Implementation

- `src/decode_arena.rs` (new, `runtime::decode_arena`): configuration, size classes, the per-device
  `DecodeArena` (free list, cap, high water, last-resort release), process-wide counters and
  `/metrics` stats. Unit tests:
  - configuration validation;
  - class alignment, slack and monotonicity;
  - reuse waits for the reader generation, best fit;
  - cap admission, cancel and high water;
  - last-resort release keeps live buffers accounted;
  - published per-device stats.
- `src/runtime.rs`:
  - `Pool.arena` and `Pool::arena_checkout` / `release_arena_idle`;
  - `Dev.arena`, with the arena return in `Dev::drop` and the accounting in `Dev::release`;
  - `Runtime::buffer` arena branch, with the `buffer_new_plain` / `buffer_hand_out` helpers
    shared with the pooled path;
  - `set_decode_arena_scope`, `pooled_buffer`, and the bypass in `buffer_on` / `on_device` /
    `vector_ptr`;
  - tagged `alloc_trace`.
  - Test `decode_arena_survives_reclaim_and_trim_and_waits_for_readers`: `reclaim` and `trim` do
    not touch arena buffers, reuse waits for a completed snapshot, last-resort release, and
    `Dev::release` accounting.
- `src/moe.rs`:
  - `pooled_buffer` for the peer-collect `compact` buffers and the two-home exchange buffers;
  - the last-resort arena release in `release_pressure`;
  - the `note_expert_fill` counter at full-slot fills.
- `src/model.rs`: the decode scope around drafting and the decode groups.
- `src/api.rs`: `/metrics` `decode_arena`.
- `docs/engine.md` flag rows; `benchmarks/harness/gen_override.py` / `override.yml` passthrough.
