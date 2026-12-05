# Research: closing the remaining gaps to vLLM (2026-12-05)

Desk research from the repository's own measurements and profiles; no new GPU runs (the GPUs were
busy with the fault reproduction loop). Numbers are the latest matched or near-matched comparisons
on this host at 600 W per GPU.

> **Update 2026-12-05 (later the same day).** The matched measurement on the production workload overturned §1's conclusion: on the six-stream **404k coding** fixture vLLM is ~55 % faster (430 vs 276–279 tok/s, same tokens per step, 66 vs ~100 ms per step), see `benchmarks/reports/vllm-gap-coding-20261205.md`. The profile (`profile-coding-404k-20261205.md`) showed the native step is host-bound (both GPUs idle 48 %: per-layer `capacity()` free/reallocate churn, 852 `cudaFree` per step), not kernel-bound. Promoted since: `DS4_LAZY_CAPACITY=1` (+7 % coding, +5 % 25k; round 68a) and the LSE-stride fault fix (round 68, `lse-stride-fix-validation-20261205.md`). Rejected: the decode arena (`arena-ab-20261205.md`). Items 2–5 below are superseded by the ranked levers in the profile report and TODO item 1; the "native leads everywhere but prose" framing in §1 is wrong.

## 1. Where the gaps actually are

| Workload | Native (`latest`, `dc75087`) | vLLM recipe | Status |
|---|---:|---:|---|
| Cold prefill 60k / 196k / 505k | 12.6k / 12.3k / 10.7k tok/s | 7.0k / 9.9k / 10.0k tok/s | Native leads 7–81 % |
| Exact-repeat TTFT 60k / 196k / 505k | 0.07 / 0.07 / 0.17 s | 0.84 / 0.28 / 0.47 s | Native leads |
| Warm 25k code-edit decode C1 / C4 / C6 | 294 / 518 / 529 (Dec 4); 591 upstream C6 (R67 bracket) | 241 / 449 / 487; 497–512 | Native leads 9–22 % |
| Six-client 100k essay decode | 204–224 (rounds 38–67) | ~214 warm | Parity |
| Six-client 400k prime (cold) | 172–215 s | 190 s | Parity to native lead |
| **Six-client 400k essay decode** | 166–200 (175/166 Dec 4; 196–200 R43 control; 170–184 isolated Dec 4) | 188–207 (193/188 Dec 4; 196/202/207 Dec 1) | **vLLM leads 0–13 %** |
| First C1 wave after other work: first-token delay | 2.31 s | 0.28 s | vLLM leads (one request per boot/shape) |

Everything that was behind in the November headline replay (C4/C6 warm decode −10–12 %, cold
prefill 12–16× slower) is now ahead. The one regime where vLLM still leads is six-client decode at
~400k tokens per session, and only on the prose (essay) fixture; both engines vary ±8 % wave to wave
there, so part of the gap is noise. Important caveat: **there is no matched vLLM number on the 404k
coding fixture** (`tools/long_decode.py` histories), which is the production workload. Native
measured 252–285 aggregate tok/s on that fixture at 375 W in November; vLLM is untested on it.

## 2. Why the 400k prose regime is different (from the engine's own profiles)

Rounds 32–42 profiled this regime repeatedly (nsys `pld2`, `plz`, `p36`, `p38`, perf `perf1/2`):

- **It is latency-bound, not bandwidth-bound.** At 25k the step is bounded by expert weight reads
  (~150 distinct experts × 12.7 MB per layer per six-client step). At 400k on essays the code-tuned
  drafter proposes 1.08 and lands 0.77 tokens per round (versus ~3.4 accepted per round on code), so
  each step carries ~12 verification rows instead of ~30, the kernels shrink, and the ~120 launches
  per MoE layer pass plus the per-layer dependencies dominate: each GPU is busy only 35–42 % (round
  38 profile), with 2.66 s of 12 GPU-seconds spent waiting on the other GPU, 1.6 s in host code and
  1.0 s in launch latency.
- **Owner/peer alternation.** Layers 0–19 are owned by GPU 1 and 20–39 by GPU 2. Attention, the
  indexer, dense GEMVs and the residual path run on the owner while the peer idles; only the expert
  pass is shared. ~2.5 dense-input handoffs (avg 131 µs) plus the peer collect (114 µs) per layer
  are producer waits, not copy time. One GPU works alone 42–59 % of a decode window.
- **Expert misses from prose routing.** The pinned hot set is code-tuned. Essays route outside it:
  0.4 misses per layer, 3,654 uploads per 6 s at 232 µs each (~14 % of GPU time, serialized inside
  the layer because a miss must be resolved before the layer's expert pass). A code+prose hot set
  gained +4 % on essays and lost 5.5 % on coding, and was rejected because production is coding.
- **Cache room is worth a lot here.** 1 GiB instead of 4 GiB expert headroom was +9 %; a 2.6 GB KV
  mirror cost 7–10 %; tensor-parallel decode attention (KV mirrored on the peer) cost 20 %.

What vLLM does in this regime: tensor parallelism over everything (both GPUs run every layer's
attention, dense and expert shards; one small all-reduce per layer, so no owner-only phase), full
decode-only CUDA graphs (`FULL_DECODE_ONLY`, capture sizes 1–36, so no launch latency or host code
on the step), DSpark k=5 probabilistic drafting trained on general text, and CPU execution of
non-resident experts. It pays for this with worse expert bandwidth use at short context (−9–22 %
at 25k) and slower prefill.

## 3. Levers already measured in this regime (do not repeat)

| Lever | Result at ~400k ×6 | Verdict |
|---|---|---|
| Stream-ordered transients + allocate-first (`DS4_ASYNC_TRANSIENTS=1`, `DS4_RESERVE_ON_FAIL=1`) | 198/195 → 209 | Unsafe (Xid 31 with side-stream readers); rolled back twice |
| Lazy capacity, pool size classes, reclaim variants, fused GEMV, deferred miss check (`NOWAIT`) | all flat (±2 %) | Host-side cuts no longer pay |
| CPU experts for misses (recipe `cpuexp`), with/without sync-free MoE | flat to −10 % | 24-core host; recipe authors saw the same |
| Expert prefetch from a lookahead router (`DS4_PREFETCH`) | −9 / −16 % | Extra router + readback + evictions cost more |
| Tensor-parallel decode attention (`DS4_DECODE_TP`) | −20 % | KV mirror evicts experts |
| Two-home decode (`DS4_HOMES=2`), exact | −11–13 % at C4/C6 | One host thread issues ~100 kernels per layer per GPU; lanes never overlap |
| Owner-side dense copies, peer move, drafter confidence gate 0.2, pool trim | −2 to −15 % | Rejected |
| Stream-wide expert-slot fence (Dec 4) | −27 to −57 % | Rejected; also did not fix the fault |

## 4. Levers that remain, ranked by (expected gain × likelihood) / cost

1. **Measure the gap on the production workload before building anything** (GPU: ~2 h). Run the
   404k *coding* fixture (`tools/long_decode.py --histories ... --clients 6 --output 768 --rounds 6`)
   on native and on the vLLM recipe in one session, alternating arms, plus the essay fixture with
   ≥3 waves per arm. If native leads on coding at 400k, the only remaining vLLM lead is a fixture
   the production agents never produce, and items 3–5 move to "nice to have". Also run the essay
   fixture once with `deploy/profiles/reference-drafter.yml` (released DSpark, k=5) to see how much
   of vLLM's essay advantage is draft acceptance rather than engine structure. Cost: harness only.
2. **Decode warm-up at boot** (0.5 day, lossless): the first single-client wave after other work
   pays 2.31 s to first token versus 0.28 s on vLLM. `DS4_WARMUP` runs one prefill-shaped prompt
   only; add a short decode (1, 4 and 6 rows, with the drafter) so the first real request does not
   pay first-shape costs. Affects the first request of a boot only, but that is what every
   benchmark harness measures first.
3. **Full-step CUDA graphs for the resident decode path, bucketed by row count** (multi-day,
   lossless, high risk). At 25k this was flat because the step is bandwidth-bound; at 400k it is
   not, and launch latency + host code are ~2.6 s of 12 GPU-seconds (round 38). The capture-stream
   plumbing exists (`ds_stream()`, round 38); MoE-group graphs were tried, full-step was not.
   Blockers to design around: per-layer route read-back (device routing already exists), expert
   misses (fall back to the eager path for steps with misses, like vLLM falls back for shapes it did
   not capture), variable verification length (bucket by rows: 1 2 4 6 8 12 16 24 32 36, as vLLM).
   Expected: 10–20 % at 400k prose, ~0 at 25k. Graphs are also the enabler for item 4.
4. **Two-home decode re-run on top of graphs** (multi-day). The exact two-home implementation lost
   because a single host thread could not issue two lanes fast enough; with each lane's
   attention+dense segment replayed as a graph (or one host thread per home), the owner-only phases
   of the two homes overlap. This attacks the largest structural block (one GPU alone 42–59 %) without
   mirroring KV. Expected 15–25 % at 400k, some gain at 25k. Needs the item 3 groundwork first.
5. **Session-aware drafter policy** (1–2 days): accept-rate-driven choice between code-tuned and
   released drafter weights per session would raise tokens per step on prose. Cost caveat: the
   drafter's 384 experts (~4.8 GiB) are not pinned in production (correction 2026-12-05: `DS4_HOT_PIN`
   pins backbone experts only; see `drafter-host-time-2026-12-05.md`), the LFU holds them on the
   drafting GPU and they already miss at 404k; holding two drafters
   costs expert-cache room, which this regime cannot spare (see §2). Only viable if item 1 shows
   acceptance is the bulk of the essay gap and a shared-expert layout can be found.
6. **vLLM's layout (rank shards everywhere, TP decode experts)**: the one change that removes the
   alternation for both prompts and decode (`static-expert-placement.md`). Multi-week; would also
   give up the short-context lead that comes from expert-parallel decode. Not recommended now.

Not worth re-opening: allocator-call reduction, CPU experts, prefetch, TP attention, async
transients, the stream-wide slot fence.

## 5. Measurement rules for this regime

Both engines vary ±8 % wave to wave at 400k ×6; the two-wave `long_ctx.sh` sample is too small.
Use ≥3 measured waves per arm, alternate arms in one session (A1, B, A2), hold 600 W per GPU and
the CPU cap fixed, fresh isolated prefix tier per arm, and report prime seconds separately from
decode. Any candidate must also hold the 25k C6 result (529–591 tok/s depending on harness) and pass
the 400k needle gate, and must not reduce expert-cache room.

Sources: `benchmarks/reports/full-native-vs-vllm-20261204.md`, `peer-lifetime-round67-followup-20261204.md`,
`slot-pool-internal-deps-20261204.md`, `long-context.md`, `headline-reference.md`, `kernel-scratch-round67.md`;
`benchmarks/experiment-ledger.md` rounds 31–43 (long-context profiles, allocator bisection, prefetch, CPU
experts, TP attention); `docs/research-next-levers-2026-11-30.md`, `static-expert-placement.md`,
`session-parallel-attention.md`, `context-parallel-attention.md`; vLLM recipe template
`~/llm/model-cli/templates/models/dsv41-flash-exl3.yml` (`FULL_DECODE_ONLY` graphs, DSpark k=5, CPU experts).
