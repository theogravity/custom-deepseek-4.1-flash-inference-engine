# Next experiments to close the vLLM gap (2026-12-05, afternoon)

Target: six-stream 404k coding decode, native ~299 tok/s (~100 ms per step after `DS4_LAZY_CAPACITY=1`) versus vLLM 430 tok/s (66 ms per step, same tokens per step). Source of numbers: `benchmarks/reports/profile-coding-404k-20261205.md`, `alloc-flags-coding-20261205.md`, `arena-ab-20261205.md`, `vllm-gap-coding-20261205.md`.

## Where the remaining ~34 ms sit (per 404k step, untraced estimates)

| Block | ms | Status |
|---|---:|---|
| Host expert acquisition: `cudaFree` of reclaimed transients, event bookkeeping, host code | ~25 after lazy capacity (43 before) | lazy capacity removed `capacity()` on miss-free layers; ~456 of 704 allocations per step remain because 0.75 misses per layer leave ~21 layers running `capacity()` |
| Attention-phase `cudaMalloc` of per-step transients | ~11 | sizes change every step, so the pool misses |
| Owner-only attention + indexer while the peer idles | ~27 wall | two-home threading (branch ready) targets ~7 of it |
| 40 route read-back syncs | ~17.6 | includes genuine GPU wait; API overhead part unknown |
| Drafter host time | 7–9 | batch-select and owner pinning in qualification; rest is allocation churn and misses |
| Expert fetches: 29.9 per step (20.2 peer copies, 9.7 host uploads) | ~2.3 serialized + the `capacity()` they trigger | code-tuned pinned set still misses on 404k coding |

## Experiments, ranked by (expected ms × likelihood) / cost

E0. **Re-profile after each promotion** (GPU, 30 min each): light nsys of one 404k coding wave with `nsys_families.py`, to re-baseline the table above. Always first.

E1. **Env-only re-tests in the new regime** (GPU, ~1.5 h, A/B/A on the coding fixture): `DS4_RESIDENT_NOWAIT=1` (deferred miss check; flat or worse before lazy capacity, when the step was bound by other host work), `DS4_POOL_CLASSES=2` on top of the promoted set (pool misses −5× in traces; was flat on essays), `DS4_FAST_BUILD` already on. Expected 0–5 ms; cheap, so worth settling.

E2. **Re-plan the pinned hot set from 404k coding routing statistics** (GPU ~2 h + plan build): record `DS4_EXPERT_STATS` on the coding fixture, build a new `plans/cold-*.json` with `tools/make_plan.py`, A/B fills per token and tok/s on coding, then check 25k C6 and essays for regressions (the Nov 30 code+prose plan lost 5.5 % on coding; a coding-404k plan should not). Fewer misses cut uploads, peer copies and the remaining `capacity()` calls. Expected 3–8 ms.

E3. **Decode arena v2: per-step bump arena with same-stream reuse** (code 1–2 days, then GPU A/B/A). The v1 free-list arena lost because its fenced quarantine needed ~2–3 layers of working set and hit its cap, taking expert-cache room (fills tripled at 25k). v2: reset per step, reuse buffers only on the owner device's main stream where stream order alone guarantees the previous use completed (no fence), exclude anything a side stream or the peer reads (same exclusion list as v1), cap ~256 MiB, log the per-step high-water mark. Removes most of the ~25 + 11 ms of allocator churn without a standing cache-room cost if the per-step working set is a few hundred MiB. Risk: the indexer selection workspace (46 MiB per session at 404k) dominates the working set; see E5.

E4. **Two-home decode with per-home issuing threads** (GPU 1 day): branch `experiment/two-home-threads` a3d9db9, reviewed. Expected 0–7 ms; also the only lever for the owner-only attention phase. Validate with `DS4_LAZY_CAPACITY=1` on (frees would otherwise couple the threads).

E5. **Indexer selection workspace diet** (code 1–2 days): chunk the per-session score buffer (r × W floats, W = context/4) so the per-step transient volume drops several-fold; helps E3's cap and cache room, and may trim the 3.4 ms indexer. Lossless if the top-k merge is exact.

E6. **Route read-back without `cudaMemcpy` syncs** (multi-day): GPU-written routes into a pinned mapped mailbox polled by the host; removes 40 blocking API calls per step but not the wait for the router kernel. Gain bounded by the API overhead share of the 17.6 ms; measure that share in E0 before building.

E7. **Per-home batched drafting** (after E4): with sessions on two homes the drafter proposes one session at a time; batching per home recovers grouped-draft efficiency.

Not worth re-running: reclaim floors, pool classes alone, CPU experts, lookahead prefetch, TP attention, async transients, the stream-wide slot fence, full-step graphs with step-level miss fallback.

## Order of execution
GPU: finish the candidate-r68 flag qualification → E0 → E1 → E2 → E4 → (E3 when ready) → E0 again. CPU in parallel: E3 implementation now (worktree from `candidate/r68`), E5 after E0 confirms the indexer workspace share.
