# Session-homed attention with one merged expert pass (item A design, 2026-11-30)

## Why

Both profiles taken on the round-21/20d images say the same thing: the engine's
limit is no longer idle time on both GPUs but time where **one GPU works alone**.

| window | both busy | one GPU alone | both idle |
|---|---|---|---|
| fresh 196k prompt, round 21 (4 s at ~50k) | 45 % | **51 %** (dev0 31, dev1 20) | 4 % |
| six-client decode, round 20d (4 s) | 31 % | **59 %** (dev0 28, dev1 31) | 10 % |

What runs during the alone time is the owner-only part of every layer:
attention (`fast_qk/pv/keys`, `sparse_mla`), the indexer (`score_packed_keys`),
the dense GEMVs/GEMMs (`mx_project`, cutlass), the residual path (`expand`,
hyper-connection `stable_dot`/sgemm, `prepare`), plus the copies the other side
waits for (prompt: the 168 MB fp32 reduced expert output back to the owner, the
TP-dense wires). Layers 0–19 are owned by GPU 1 and 20–39 by GPU 2, so during a
layer's owner-only phase the other card has nothing to do: the expert phase is
the only part both cards share.

At ~30 rows per decode step these owner-only kernels are tiny (15 µs intervals,
~17 launches per layer) and kernel-bound, not launch-bound: fusing or
graph-capturing them cannot recover the alone time (the round-21 no-wait decode
and the per-group graphs were flat). The two-lane decode pipeline (lane A on
layer L of GPU 1 while lane B runs layer L+20 on GPU 2) was rejected twice
(C6 432 vs 502) because it also split the expert pass: each lane re-read the
~150 routed experts of the layer, and expert weight reads are what bounds decode.

## Design

1. **Session home.** Every session gets a home GPU at admission (alternating, or
   by load). Its attention state for all 40 layers — KV windows, compressed
   CSA2 sources, indexer tables, DSpark features — lives on the home. A row of a
   session never changes device during a step; the layer-20 activation move
   disappears (23 ms per 8k chunk today).
2. **Dense weights on both GPUs.** The per-layer dense tensors (attention
   projections, indexer, compressors, hyper-connection, shared expert, norms) are
   5.09 GiB for all 40 layers in the checkpoint, i.e. 2.5 GiB extra per GPU to
   hold the other half. That is ~200 hot experts per GPU (12.7 MB each) out of
   5,200; the cold plan absorbs them. `head.weight` (1.23 GiB) stays on one GPU;
   the final rows of the other home are copied over (rows × 5120 floats).
3. **Per layer, both homes in parallel.** Attention + dense + residual for the
   rows homed on GPU 1 run on GPU 1 while GPU 2 does the same for its rows (two
   host threads or two streams; the prompt path's `DS4_PROMPT_THREADS` already
   runs one host thread per device).
4. **Symmetric exchange, one expert pass.** Each GPU stages its rows' x to the
   other (decode: ~0.5 MB; prompt: half-precision 84 MB as today). Both GPUs run
   the router on *all* rows (deterministic, so identical routes on both) and run
   the experts they hold — the parity-pinned hot set and the cold ring exactly
   as now — over all rows. Each GPU reduces per token the outputs of its experts
   for the *foreign* rows and sends those partial sums back (decode: tiny;
   prompt: 168 MB, same as today's collect, now in both directions and
   overlapped on the transfer stream). A row's own home adds the received
   partial to its K-slot buffer and runs `finish`/expand exactly as today.
5. **Class.** For a row homed on the device that owns the layer today, the slot
   layout and the summation structure are unchanged (home experts in route-rank
   slots, the other side's partial added where the peer's lands now) — identity
   expected. Rows homed on the other device see the roles swapped (the odd
   experts fill the slots, the even sum arrives as a partial): a sibling class,
   deterministic, to be quality-probed like the GPU-router class was.

Expected effect: decode step time at C6 drops by up to the halved alone time
(59 % → ~30 % of the step, i.e. up to −30 %; realistically +15–25 % tok/s), C4
similarly, C1 unchanged (one home). Prompts: flat except the removed move
(−2.6 % per chunk) and, with two concurrent prompts, overlapped attention.

## Staged plan (each step gated: bit-identity where claimed, C4/C6, fresh 60k/196k, 10/10 196k)

1. **Per-device weight caches** — `matrices`/`upper_rows` keyed by
   `name@device` like `vectors` already are; `linear_dev` uploads on the current
   device when missing. No behaviour change under the layer-staged policy, so
   zero VRAM change and bit-identical. (Done 2026-11-30: fresh 60k/196k flat,
   identity, unit tests.)
2. **Home plumbing with one home.** (Done 2026-11-30 as `DS4_HOME=<0|1>`,
   default off.) `Runtime::layer` binds every layer to the home; `rt.layer()`
   was already the single policy point, so attention state, prefix restore,
   drafter layers and the head-parallel split followed without changes. The
   expert partition swaps roles on layers whose pinned owner share lives on the
   other GPU (`primary_has`, device parity codes), so the static hot set stays
   valid; the layer-20 move is skipped on the same device. Fresh 60k/196k flat
   (7.40 / 20.64 vs 7.435 / 20.53), deterministic, no extra cold hits.
   Class: **decode is unchanged** — the peer's per-route outputs are collected
   into rank-ordered slots (`destinations = token·K + rank`), so the K-way sum
   does not depend on which device computed an expert. **Prompts form a sibling
   class** — the peer reduces per token and the sum lands in one rank slot
   (`scatter_sum`), so swapping the reduced parity changes the fp32 order
   (greedy 6.2k diverges from `halfQ` after 628 characters). Quality probe
   (GSM8K-200 / HumanEval-164 vs 98.5 / 97.6 %) running 2026-11-30 03:30.
3. **Two homes, symmetric MoE.** Alternating admission; per-layer concurrent
   attention per home; the symmetric exchange. This is where the gain lands.
   Decode (the resident path, `forward_resident`) generalises cleanly: today
   the primary routes its rows on the GPU, `PeerWork::begin` opens the link,
   `ds_moe_peer_routes` + `ds_moe_peer_stage` pull the packed routes and x to
   the peer, both devices build descriptors for their parity over the same
   rows (`ds_moe_build_decode`), run `ds_moe_run_resident`, and
   `ds_moe_peer_collect` scatters the peer's per-route rows into the primary's
   rank slots. With two homes each device is primary for its own rows and peer
   for the other's: two links (h→p, p→h), each device pulls the other's packed
   routes and x, builds its parity's descriptors over the concatenated rows
   [own; foreign] — **one expert pass per device per layer**, the property the
   two-lane pipeline lacked — and runs two collects (its foreign rows out, the
   other side's rows for its own tokens in). Arithmetic per row is identical to
   today (rank slots), so decode stays in the production class. The step loop
   follows the existing two-lane code in `batch.rs` (per-lane h/mix/features),
   with the lanes on different devices at the same layer and one merged MoE
   call. Peer-copy ordering follows the round-16/18b rules (pull on the
   consumer's null stream, deferred frees, no pushes into another device's
   transient). Prompts keep the one-home MoE (sibling class for sessions homed
   on the second stage).
4. **Balance.** Home by load (rows and context), KV budget per GPU, fallback to
   one home when the other GPU is short of VRAM.

## Decode budget per layer (round 22, C6, nsys + NVTX, 2026-11-30)

| part | per layer | share |
|---|---|---|
| one GPU alone (owner attention, indexer, dense GEMVs, residual, split imbalance) | 2.1 ms | 59 % |
| both busy (expert pass) | 1.14 ms | 32 % |
| both idle (host: descriptor acquire/launch gaps) | 0.35 ms | 10 % |
| **layer** | **3.6 ms** | |

Host side: `res_wait` (router read-back, absorbing the owner-only queue) 1.84 ms,
attention launches 0.69 ms, `res_launch` 0.23, `res_acquire` 0.23. Two homes
running their attention concurrently cut the alone time to ~1.05 ms: up to
−29 % per step at C6, i.e. the 547 tok/s of round 22 → ~700–770 if the merged
expert pass and the two exchanges add nothing. Single home measured flat
(574 / 544 vs 578 / 547), as predicted: the alone time moves, it does not shrink.

## Open questions

- The hot-set budget: 2.5 GiB of dense per GPU out of the pinned set; verify the
  505k single-session VRAM margin (1.97 GiB today) before enabling step 2 by
  default — the plan generator (`tools/make_plan.py`) can pin ~200 fewer experts.
- Prompt path with two homes: the head-parallel split (peer attends heads 32–63
  from mirrored pages) assumes the owner/peer roles of a single prompt; two
  concurrent prompts on different homes would each want the other GPU's help.
  Serve them in turn first.
- Engram: the gather is per token on the host; `apply` runs on the home.

## Step 3 result (2026-11-30 11:00–11:30)

Implemented: per-session homes (`DS4_HOMES=2`), home-bound entry points, home-major
decode lanes, per-home drafts, and the merged expert pass (`DS4_HOMES_MERGE=1`,
`native/homes.cu`). Correct: all 60 C4/C6 outputs identical to the layer-staged
run. Slower: C4 / C6 497 / 484 vs 574 / 544.

Why: the profile of the merged path still shows ~60 % single-GPU time. One host
thread issues lane A's ~100 kernels per layer (1–30 µs each), then lane B's; each
lane's GPU time is about equal to its host issue time, so GPU A finishes as the
host turns to lane B and idles until the MoE. The two attention phases never
overlap. The merged path also adds a second router read-back wait and the
exchange bookkeeping.

Consequence: the design is sound but gated on host issue time. The levers, in
order: (1) fewer launches per layer (fuse the dense GEMV trio `prepare` →
`mx_project` → `mx_sum`, one launch per projection instead of three; batch the
per-session `fast_*` attention kernels), (2) no synchronous host calls inside the
layer (pinned uploads, pool reuse — both measured on the single path first),
(3) a host thread per home so the two lanes are issued concurrently (needs a
split of `Runtime` into shared read-only weights and per-thread device cursors),
(4) CUDA graphs for the per-lane attention segment. With (1)–(3) the two-home
path should realise the −30 % step time the alone-time budget promises.
