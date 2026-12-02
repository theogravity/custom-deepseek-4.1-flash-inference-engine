# Design: two-micro-batch decode pipelining

Status: implemented behind `DS4_DECODE_PIPELINE=1` and **rejected** (2026-11-29): bit-exact but C6 479.6 vs 556 tok/s. Two half batches double the per-layer fixed costs (expert groups, router syncs, peer begin/end, launches), which outweighs the overlap at ~30 rows per step. The staging-buffer race it exposed in `ds_moe_peer_stage` is fixed. Next direction: GPU-resident routing and expert dispatch for decode so the host leaves the per-layer loop except on cache misses.

## Why

Nsight capture of a C6 decode window on round 12 (NVTX ranges, 4.07 s):

| Host phase (per layer) | Host time | GPU 1 busy | GPU 2 busy |
|---|---|---|---|
| `moe` (router GEMM, shared expert, router wait, routes, expert dispatch) | 1.67 ms | 36% | 47% |
| of which `router_wait` (host blocks for the logits D2H) | 1.07 ms | 36% | 53% |
| `attention` | 0.44 ms | 72% | 65% |
| `routes` (CPU top-k) | 0.28 ms | 13% | 14% |

Whole window: GPU 1 44% busy, GPU 2 53%. One decode step is one batch of all
decoding sessions (`decode_group` → `forward_batch` → `forward_layers`), so each
of the 40 layers has a serial chain: launch attention and dense kernels → launch
router GEMM and shared expert → **block for the router scores** → route on the
CPU → launch the expert groups (expert-parallel across both GPUs, already
event-ordered via `PeerWork`). With ~30 rows per step the GPU work per layer is
short, so the chain is dominated by the router round trip and launch gaps. The
per-layer syncs cannot be removed (routes are needed on the host to pick expert
slots), but a second independent batch can fill them.

## Shape

Split the decoding sessions into two micro-batches A and B (by session, so
every token's KV, draft state and outputs stay per-session; 6 clients → 3+3).
Run both through the layers interleaved on the same inference thread:

```
for layer in 0..40:
    attention(A, layer); expand(hA)        # GPU async
    attention(B, layer); expand(hB)        # GPU async
    moe_start(A): router GEMM, shared expert, start logits D2H
    moe_start(B): router GEMM, shared expert, start logits D2H
    routes(A) = wait scores(A); CPU top-k      # GPU runs B's router/shared meanwhile
    dispatch(A): expert groups on both GPUs    # GPU
    routes(B) = wait scores(B); CPU top-k      # GPU runs A's experts meanwhile
    dispatch(B)
    expand(hA, yA); expand(hB, yB)
```

Each micro-batch keeps its own `h`, `mix`, `ForwardItem` list, `RouterRead`
(two pinned score buffers and events instead of one) and `PeerWork` link
(two `PeerEvents` per device pair). The layer-20 stage move (`move_activation`,
a host round trip for decode) happens per micro-batch; B's move overlaps A's
first dev-1 layer.

Expected ceiling: the window had the GPUs idle ~50%; with the other batch's
kernels filling router waits and launch gaps, 25–40% shorter steps at C6
(556 → 700–780 tok/s). C1 is unchanged (one session cannot be split); C2–C3
gain less.

## What has to change

1. `moe::forward` splits into `start` (router GEMM, shared expert, D2H start)
   and `finish` (wait, routes, dispatch). The TP2 prompt path is untouched
   (prompt chunks stay single-batch).
2. `batch.rs::forward_layers` gets a two-batch variant used by `decode_group`
   when there are ≥ 2 sessions and `DS4_DECODE_PIPELINE=1`; the single-batch
   path remains the default until the A/B passes.
3. `RouterRead` and `PeerWork` become per-micro-batch (index 0/1) in
   `DeviceCache`; the expert cache itself is shared (one thread, so no races).
4. Engram gathers and the DSpark feature capture run per micro-batch as today
   (they take `items` slices).
5. Logits/readout: per micro-batch, then merged in `decode_group` order.

## Correctness

Per-token arithmetic does not depend on which other rows share a GEMM for the
kernels in use here (the S8B expert kernels work in 128-row jobs; cuBLAS dense
GEMMs may pick different tiles for a different M, which can move the last bit).
Gate: the edit benchmark's per-prompt hashes at C4/C6 must stay as consistent
as today (hashes=4/6 per prompt set), plus the fresh-process 196k reproducer
(20 runs) because `PeerWork` and `RouterRead` lifetimes change.

## Measurement

C4/C6 `edit_scaling` (7 waves, means of 3 alternating pairs), mixed
prefill+decode (`tools/mixed_prefill_decode.py`) for the agent pattern, and the
decode NVTX profile (`benchmarks/harness/profile.sh`) to confirm GPU busy rises.

## Risks

- Expert-cache thrash: two batches touch 2× the experts per layer in quick
  succession; LFU should hold since the union is the same as one batch.
- Latency fairness: B's tokens finish half a layer later than A's; irrelevant
  at step granularity.
- Complexity in `forward_layers` (already handles bounded replay, capture,
  Engram prefetch): the two-batch variant should be a separate function that
  supports only the decode case.
