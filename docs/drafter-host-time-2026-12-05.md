# Drafter host time per decode step (2026-12-05)

TODO item 1, lever 4 of the [404k coding profile](../benchmarks/reports/profile-coding-404k-20261205.md): "the drafter takes 7.3–9.0 ms per step on the host clock against 0.7 ms of drafter kernels; estimate 3–6 ms". This note attributes the drafter window from the same captures, lists the lossless reductions built on `experiment/drafter-host-time`, and gives the GPU validation plan. No GPU was used for this work; nothing here is a measured speed-up.

## Premise correction

The drafter's GPU work is not 0.7 ms per step. The profile's "head / sampling / drafter" family only covers the head, sampling, `markov_parts`/`finish_parts` and `confidence` kernels. The drafter's three MTP stages run ordinary kernels that the family table books elsewhere: per-request attention projections (`mx_project`), the drafter's expert GEMV (`project`, 6 launches per step) and `attend` (18 per step = 3 stages × 6 requests; the profile's "attention flash/sparse attend 0.85 ms" row is the drafter's `ds_draft_attend`, not target attention). Inside the drafter window the drafter's device (device 1, the layer-39 GPU) runs **5.1 ms of kernels at 404k (4.7 at 25k)** and device 0 another 1.3 ms (peer halves of the split dense projections).

The window also contains the drafter's own MoE stages, which take the host-routed `moe::forward` path: three router read-backs, three host top-k and the drafter's expert-cache misses. At 404k the drafter misses **1.3 experts per step**: these are the "1.3 synchronous host uploads per step in the early cold-expert path (`ep_groups`, 432 µs each)" in the profile, which belong to the drafter, not the target. The drafter's 384 experts are **not pinned** in production: `DS4_HOT_PIN=1` pins backbone experts only (the boot-2 log says `10460 experts loaded and pinned`; 11,228 would include 2 × 384 drafter experts). They are pinned only with `DS4_PIN_DRAFTS=1`, which production does not set; `docs/engine.md` said otherwise and is corrected on this branch.

So the share of the drafter window during which the drafter's GPU idles is 3.7 ms at 404k and 1.9 ms at 25k (light trace), not 7–9 ms, and most of the 404k part is the same allocator churn and cache pressure that lever 1 targets, not drafter code.

## Method

`benchmarks/harness/analysis/nsys_drafter.py` on the boot-2 light captures (`b2-coding404k.sqlite`, `b2-c6-25k.sqlite`, CUDA + NVTX, untouched since the profile; output in [`drafter-host.txt`](../benchmarks/results/agents/profile-coding-404k-20261205/drafter-host.txt)). A drafter window runs on the engine thread from the drafter's `gather_embed` launch (device 1) to the end of its last selection read-back, immediately before the target's `gather_embed` (device 0). It is split at the first `markov_parts` launch into *forward* (noise embedding, three stages, head) and *select* (Markov chain, confidence head, read-backs). For each window the script reports GPU busy time per device, kernels, CUDA API time, NVTX sub-ranges, the device-1 idle time split by engine-thread activity, and host time attributed to the kernel or copy it precedes. 51 windows at 404k, 68 at 25k. The drafter has no NVTX range of its own; under tracing the window is 9.46 / 6.67 ms against 7.3–9.0 / 5.1–6.1 ms `draft_ms` untraced (`DS4_STEP_TIMING`, which times `learned_proposals` only), so read the API rows as upper bounds, as in the profile.

## Attribution (ms per step, light trace; 404k coding / 25k C6)

| Phase (code at `1b97cd0`) | 404k | 25k | What it is |
|---|---:|---:|---|
| **Drafter window** (`model.rs:1047` → `learned_proposals` → `draft.rs:propose_many`) | **9.46** | **6.67** | untraced `draft_ms` 7.3–9.0 / 5.1–6.1 |
| Device 1 busy (kernels + copies) / device 0 busy | 5.74 / 1.70 | 4.74 / 1.58 | kernels: `mx_project` 1.68, expert `project` 0.98, `attend` 0.85, `markov_parts` 0.56 + `finish_parts` 0.09, `confidence` 0.03, rest ~0.9 |
| **Device 1 idle inside the window** | **3.72** | **1.92** | the host-attributable part |
| *Forward* (`draft.rs:126–154`) window / device-1 idle | 7.27 / 3.16 | 4.69 / 1.40 | |
| ↳ drafter expert misses: acquisition before `slot_table_set` (`moe.rs:5822` `Placement::prepare`, evict/reclaim) | 1.21 host (2.5 inserts) | 0.13 (0.2) | incl. `cudaFree` 0.34 (reclaim churn) |
| ↳ synchronous 13.3 MB expert uploads (`ep_groups`, `moe.rs:5923`) | 0.66 host, 1.3 per step × 432 µs GPU | 0.09, 0.1 per step | drafter experts not pinned |
| ↳ router read-back, 3 × `cudaEventSynchronize` (`router_wait`, `moe.rs:5748`) | 0.68 (0.23 idle) | 1.27 (0.45 idle) | waits for the stage's attention + router; mostly GPU-bound |
| ↳ host top-k (`routes`, `moe.rs:5754`) | 0.17 | 0.15 | |
| ↳ per-request attention loop allocations (`draft.rs:132–142`, `draft_attention.rs:301–330`): `cudaMalloc` before the 35,840 B (7 × 1280) peer copy and before `attend` | 0.83 host (0.68 `cudaMalloc`) | 0.27 (0.14) | pool misses after `capacity()` reclaims (lever 1) |
| ↳ per-request input slices and output `copy_into` (`draft.rs:137, 142`): 36 D2D copies of 143 KB | 0.20 host | 0.09 | |
| ↳ kernel launches (613 / 571 per window) | 1.36 API, 0.24 idle | 1.17, 0.17 | mostly overlapped with GPU work |
| ↳ host code with device 1 idle (no CUDA call) | 1.45 | 0.49 | spread over many <20 µs gaps; grows with the allocator path at 404k |
| ↳ rotary angles + pinned H2D (`draft_attention.rs:57`, 6 per step) | 0.03 | 0.03 | |
| *Select* (`draft.rs:166–198`, `confidence.rs:111–139`) window / device-1 idle | 2.19 / **0.56** | 1.97 / **0.52** | |
| ↳ 12 synchronous 28 B DtoH (`to_host` scores + `token_ids` ids per request, `ds_copy_f32` → `cudaMemcpy`, `dense.cu:538`) | 1.72 `cudaMemcpy` API incl. the slice copies (0.33 idle) | 1.56 (0.30) | the first one drains the forward; each later one waits for its request's chain |
| ↳ per-request slices: logits 3.6 MB, hidden 573 KB, mix 672 B (18 D2D copies + allocations) | 0.14 `cudaMalloc` + copies | 0.12 | |
| ↳ host code between requests (device 1 idle) | 0.20 | 0.19 | the next request's 15 launches are issued only after the read-back |
| Confidence gate, budget allocators (`confidence.rs:302`, `allocate_*`) | < 0.01 | < 0.01 | production: threshold 0.4 (+0.1 batch delta), no adaptive budget |
| `Gate::configured` env reads per step (`draft.rs:155`) | < 0.01 | < 0.01 | |
| Prompt/output lookup proposals (`model.rs:976–983`, `prompt_lookup.rs:100`) | ≲ 0.01 | ≲ 0.03 | median host gap before the drafter 2 / 3 µs |
| Grouped-draft bookkeeping (`learned_proposals`, `model.rs:1234`) | < 0.01 | < 0.01 | |
| Drafter end → target `gather_embed` (`plan_decode`, `begin_verify`, forward setup) | 0.11 | 0.04–0.06 | outside the drafter |
| Commit/rollback (`finish_decode`, `model.rs:1367`) | `finish_ms` 1.4 untraced | 1.7–2.1 | per session: sample read-back (8–32 B sync) then `observe` launches; each later read-back waits for the previous session's `observe` kernels (~10–20 µs each); not in the drafter window |

There are no vocab-sized DtoH copies left in the drafter: the Markov argmax and the target sampling already run on the GPU and copy back 4 bytes per row. There is no Python on the path, and no Rust loop over a vocab-sized buffer.

## What was built (branch `experiment/drafter-host-time`)

Both flags default off. Neither changes a sampling decision, the confidence gate, K, acceptance or verification.

1. **`DS4_DRAFT_BATCH_SELECT=1`** (`src/draft.rs` `select_batched`, `split_selection`; `src/confidence.rs` `launch`, `Gate::finish_host`, `ids_from_host`). For a grouped (or single) learned draft, every request's Markov chain and confidence head are enqueued first, then one synchronous copy reads all ids and confidence logits (`2 × draft rows` floats). The kernels read the head logits, hidden and mixing rows at pointer offsets inside the grouped buffers instead of sliced copies, and the requests share one Markov scratch (each position rewrites it fully before reading it; the launches are stream-ordered). The host then applies the same checks per request in the same order as before (id range, then finite confidence logits, gate truncation, trace). Same kernels, same inputs, same order on one stream, so proposals and confidence curves are bit-identical. Removes per step (six requests): 11 of 12 synchronous read-backs, the 18 D2D slice copies, 34 of 36 scratch-buffer checkouts, and the GPU bubbles between requests. `DS4_TREE_PROBE=1` keeps the per-request path. One difference is log text only: when a request yields an invalid id or a nonfinite confidence logit, the per-request path fails before launching later requests' kernels, while the batched path has launched all of them and then reports the first failing request in request order (ids before logits, the same message). Both return an error to `learned_proposals`, which logs it and retries each request separately; no KV is modified and no proposal differs. `Runtime::token_ids` now uses the same `confidence::ids_from_host` check, and the chain is enqueued through the pointer-based `Runtime::markov_into` (which `Runtime::markov` wraps). With `DS4_ADAPTIVE_DRAFT_BUDGET=1` (off in production) the measured draft time feeds the cost curve, so any speed change can change budgets there; validate with it off. The shared/adaptive budget tail moved into `allocate_budgets` unchanged so both paths use it.
2. **`DS4_PIN_DRAFTS=owner`** (`src/moe.rs` `load_hot_set`). Pins each of the drafter's 384 experts (3 × 128, ~4.8 GiB) only where the draft layers compute it: all on layer 39's device; with `DS4_EXPERT_PARALLEL_DRAFT=1` (and `DS4_EXPERT_PARALLEL=1`) the owner share (`on_primary`) there and the rest on the peer; both devices in full under `DS4_HOMES=2`. The `DS4_MOE_STATS=1` census line now also reports `draft_slots` and `peer_draft_slots` (resident drafter slots per device). `DS4_PIN_DRAFTS=1` already pinned them on both GPUs (~9.6 GiB), which wastes half: with `DS4_EXPERT_PARALLEL_DRAFT=0` (production) the drafter's MoE runs on one device. Residency only, the expert arithmetic is unchanged. It removes the 404k drafter misses (1.3 synchronous uploads and ~2.5 slot inserts with their reclaims per step) but takes ~4.8 GiB from device 1's expert cache, the GPU that already fetches 20.2 experts per step over P2P. Its A/B must therefore check target misses as well as `draft_ms`.

Not built, with reasons:

- Overlapping the drafter's host work with the target's in-flight GPU work: there is none in the current step order. The drafter needs the previous target pass's sampled token (its seed) and the target pass needs the proposals on the host (`plan_decode`, `begin_verify`, the embedding ids), so both ends of the drafter window are synchronous by construction. A pipelined step would change the schedule (and with it acceptance timing), not a lossless refactor.
- A batched Markov kernel (one launch per position for all requests, reading the 66 MB Markov head once instead of six times): cuts ~0.4 ms of device-1 GPU time and 70 launches, but it is a CUDA change whose bit-identity has to be proven on the GPU first (`markov_parts` reduces per warp in a fixed order, so an exact batched form exists).
- Views instead of the per-request attention slices (`draft.rs:137, 142`, ~0.1–0.2 ms): needs a non-owning `Dev` view in `runtime.rs`, which the decode-arena branch is rewriting.
- Batching the per-request attention projections (one `mx_project` over all draft rows): saves GPU time, but split counts depend on the row count, so bit-identity would need a kernel audit.
- GPU-side routing for the draft MoE: the GPU router flips rare near-ties (CUDA libm), so outputs would change.
- Batched sample read-back in `finish_decode`: ≤0.1–0.2 ms, and it means restructuring `decode_group` next to the `step_batch` code the decode-arena branch edits.
- Caching env reads and reusing the proposal `Vec`s: microseconds per step.
- Drafter-side allocator churn (`cudaMalloc`/`cudaFree` in the attention loop and the miss path): this is lever 1 (decode transient arena, `experiment/decode-arena`). The drafter shares it and gains with it.

## Estimate (not measured)

| Change | 404k coding | 25k C6 |
|---|---:|---:|
| `DS4_DRAFT_BATCH_SELECT=1` | 0.4–0.5 ms per step (select-phase device-1 idle 0.56 → ~0.05) | 0.4–0.5 |
| `DS4_PIN_DRAFTS=owner` | 1–2 ms per step if target misses do not rise (host acquisition ~1.2 + upload host 0.66, part overlapped) | ~0.2 |
| Lever 1 (other branch), drafter share | ~0.7–1.0 ms of drafter `cudaMalloc`/`cudaFree` | ~0.2 |

Together this is about 1.5–2.5 ms per 404k step from the drafter, below the profile's 3–6 ms; the remaining drafter window is GPU work (~5 ms on device 1) plus three route read-backs, which only a batched Markov kernel, batched projections or a captured drafter graph would reduce.

## GPU validation plan

Run on GPUs 1 and 2 only after the other agent releases them. Build an image from this branch (`docker build` per `docs/engine.md`, tag e.g. `ds4-flash-rs:drafter-host-20261205`). The branch is based on `main` (`1b97cd0`), which carries the unpromoted batched slot fence, so the control arm is **this image with the flags off**, not `latest`.

0. **Kernel-level identity.** `CUDA_VISIBLE_DEVICES=<two inference GPUs> DS4_TEST_PACK=<pack> cargo test --release --features recipe-prefill,flashinfer-prefill cuda_batched_selection_matches_per_request_kernels -- --ignored` runs `select_batched` and the per-request path (slices, `Runtime::markov`, `Gate::evaluate`) on the same random logits, hidden and mixing rows and asserts identical proposals and bit-identical confidence curves, with and without a gate, for six mixed widths, width 16 and single requests. Run it twice: plain and with `DS4_BUFFER_FILL=nan` (pooled buffers are poisoned on checkout, so a read of stale scratch, such as the shared Markov scratch, fails).
1. **404k coding A/B/A** with `benchmarks/results/agents/vllm-gap-coding-20261205/arm.sh native-coding` (same seed prime, then `tools/long_decode.py --histories histories.json --clients 6 --output 768 --rounds 6`). Set `PRIME_SAVE` to a scratch path so `histories.json` is not overwritten. Arms, alternating in one session at 600 W, fresh prefix tier per arm, `DS4_STEP_TIMING=1 DS4_MOE_STATS=1` in every arm (both pass through `benchmarks/harness/override.yml`; this branch adds `DS4_DRAFT_BATCH_SELECT` to `gen_override.py`, and `arm.sh` records `DS4_DRAFT_BATCH_SELECT`, `DS4_PIN_DRAFTS` and `DS4_MOE_STATS` in `<label>.meta`; check them there first): A1 (flags off), B1 (`DS4_DRAFT_BATCH_SELECT=1`), A2 (off); then separately C1 (`DS4_DRAFT_BATCH_SELECT=1 DS4_PIN_DRAFTS=owner`), A3, C2.
   - Identity gate (must hold before any timing is read): `rows[*].sha256` of every wave and agent equal to A1; the sorted multiset of `speculative source=learned|lookup rounds= proposed= accepted=` lines in the server log equal to A1; `/metrics` `six_target_passes`, `multi_target_passes` and `batch_steps` equal to A1 (the same number of target passes for the same tokens means the same acceptance).
   - Host time: `step-timing ... draft_ms` should drop by ≥0.3 ms for B (mean of A1/A2 as control) with `forward_ms` and `finish_ms` unchanged within the A1–A2 spread; for C, `draft_ms` should drop further and `forward_ms` must not rise (target misses on device 1). Wave tok/s is reported but is not the gate for a 0.5 ms change (waves vary ±3%).
   - C only: the hot-set log line must show device 1 with 384 more pinned slots; free VRAM (`*.vram`) compared with A.
   - Every arm: from the `moe pass=draft|verify` census lines, `expert_uploads` per pass and `draft_slots` / `peer_draft_slots`, so the drafter's saved uploads can be set against any rise in target (`pass=verify`) uploads; and per-arm counts of `grep -E 'MoE allocation OOM|scratch OOM|scratch recovery|scratch-preflight'`, which must not rise in C.
2. **Light nsys capture** of one B and one C wave (`nsys-light.yml`, `DS4_NVTX=1`, as `run2.sh`), then `nsys_drafter.py`: for B, select-phase synchronous DtoH per window 12 → 1 (one copy of `8 × draft rows` bytes instead of twelve 28 B copies), select-phase device-1 idle 0.56 → <0.1 ms, select-phase `cudaMemcpy` calls 29 → 1; for C, 13.3 MB H2D copies inside the drafter window 1.3 → 0 per step, `slot_table_set` launches inside the window 2.5 → 0, `ep_groups` 0.81 → ~0.2 ms; and with `nsys_families.py` that the target's P2P/H2D expert fetches per step have not risen by more than the drafter's saving.
3. **25k C6 check**: `edit_scaling.py --clients 6 --waves 6 --vary 7` A/B/A with the same identity gate (hashes, speculative lines, pass counts) and `draft_ms`.
4. For C (cache room changes): the 400k needle gate and the TODO's measurement rules (≥3 waves per arm, alternate arms, fixed CPU cap) before any default change. B is a pure host refactor and can become the default after step 1 passes the identity gate and shows no regression.
