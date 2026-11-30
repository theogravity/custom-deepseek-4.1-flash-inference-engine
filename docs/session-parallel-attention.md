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
   zero VRAM change and bit-identical. (Done 2026-11-30, `DS4` default.)
2. **Home plumbing with one home.** `rt.layer(L)` becomes
   `rt.stage(L, home)`; attention state creation, prefix restore and snapshots
   take the home instead of `layer >= 20`; the MoE owner for a row is its home
   for all layers. With every session homed on GPU 1 the existing asymmetric
   owner/peer MoE path serves unchanged (owner = GPU 1 for all 40 layers), so
   this step is testable alone: prompts lose the layer-20 move, decode is
   expected flat (the alone phases move, they do not shrink). Dense weights for
   layers 20–39 get uploaded to GPU 1 (+2.5 GiB).
3. **Two homes, symmetric MoE.** Alternating admission; per-layer concurrent
   attention per home; the symmetric x stage / router-on-all-rows / partial-sum
   exchange from the design. This is where the gain lands. Peer-copy ordering
   follows the round-16/18b rules (pull on the consumer's null stream, deferred
   frees, no pushes into another device's transient).
4. **Balance.** Home by load (rows and context), KV budget per GPU, fallback to
   one home when the other GPU is short of VRAM.

## Open questions

- The hot-set budget: 2.5 GiB of dense per GPU out of the pinned set; verify the
  505k single-session VRAM margin (1.97 GiB today) before enabling step 2 by
  default — the plan generator (`tools/make_plan.py`) can pin ~200 fewer experts.
- Prompt path with two homes: the head-parallel split (peer attends heads 32–63
  from mirrored pages) assumes the owner/peer roles of a single prompt; two
  concurrent prompts on different homes would each want the other GPU's help.
  Serve them in turn first.
- Engram: the gather is per token on the host; `apply` runs on the home.
