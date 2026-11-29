# Design: GPU-resident routing and expert dispatch for decode

Status: proposal (2026-11-29). Not implemented.

## Why

C6 decode profile (NVTX, round 12, 4.07 s window): GPUs 44% / 53% busy. Per
layer the host blocks ~1.07 ms for the router logits read-back and spends
~0.28 ms on CPU top-k, then launches the expert groups. With ~30 rows per step
the GPU work per layer is short, so each layer is a host round trip. The
two-lane experiment (`docs/decode-pipelining.md`) showed that adding batches
doubles the per-layer host cost; the lever is to remove the host from the
per-layer loop.

## Shape

Per layer, for decode batches:

1. **Router on the GPU** (`DS4_GPU_ROUTER` kernel, already written): scores,
   top-6, weights per token → compact routes in device memory.
2. **Grouping on the GPU**: a counting sort by expert over the routes (384
   bins, ≤ 256 rows) producing the expert-major order plus per-token rank, the
   same order `sort_by_expert` produces on the host.
3. **Slot table on the GPU**: a per-device array `slot_of[layer][expert]` of
   full-slot pointers (or 0), updated by the host whenever `DeviceCache`
   inserts or evicts a full slot (one small H2D per change, stream-ordered).
4. **Dispatch without the host**: a kernel builds the `Job`/`RoutedRow`
   descriptors from the sorted routes and the slot table, and the expert
   kernels run over them. Expert parity decides the device (even on primary,
   odd on peer) as today; the peer's descriptors are built on the peer from a
   copy of the routes.
5. **Misses**: a device-side flag marks any route whose expert has no slot.
   The host reads the flag once per layer *asynchronously* (pinned, event) and
   only when set does it fall back to today's path for that layer: upload the
   missing experts, then rerun the layer's dispatch. In steady state misses
   are rare (`expert_uploads=0` in most passes), so the per-layer sync
   disappears.
6. The LFU bookkeeping (`record_access`) needs the touched expert set: read
   back the 384-bit touched mask per layer asynchronously and apply it a step
   later; eviction decisions tolerate that lag.

Expected: the host launches a whole step without blocking except on misses;
GPU busy from ~50% toward 85–90%; step time −30–40% at C6 (556 → 750–850
tok/s). C1 gains similarly since its per-layer cost is the same chain.

## Exactness

The GPU router's scores use CUDA libm (`expf`, `log1pf`); against the CPU
router 4 of 6.9M token-layer picks differed and weights by ≤ 2.4e-7
(ledger, 2026-11-29). Decode output would therefore not be bit-identical to
today's path. This needs an explicit decision; the alternative is a
correctly-rounded score kernel (software `exp`/`log1p` matching glibc), which
is feasible for 384 values per token.

## Steps

1. Slot table + touched mask on the GPU (host keeps writing it; no behaviour
   change) and a verifier that compares it against `DeviceCache` each step.
2. Device grouping + descriptor build kernels, verified against the host
   descriptors (byte compare) with the host still driving dispatch.
3. Async miss flag; switch decode to the GPU-driven path behind
   `DS4_GPU_DISPATCH=1`.
4. A/B at C1/C4/C6 and the mixed benchmark; 20-run fresh 196k gate (stream
   lifetimes change); hash consistency per prompt set.

## Risks

- Expert eviction while a GPU-built descriptor still points at the slot: the
  host must only evict full slots after the layer's step has completed (same
  protection the TP2 prompt path uses for its shard sources).
- Speculative decoding: verification batches have several rows per session
  and `rt.verification` changes the `logical_plan` splits; the device grouping
  must reproduce them or the split logic moves to the GPU too.
- Draft layers (`Layer::Draft`) use 3 experts of a smaller set; keep them on
  the host path at first.
