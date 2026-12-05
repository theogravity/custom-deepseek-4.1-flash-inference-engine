# Where the native 404k coding decode step spends its time (2026-12-05)

TODO item 1, profile after step 1. Question: on the 404k coding fixture a native target pass takes ~100 ms against ~66 ms per vLLM step at the same tokens per step ([gap report](vllm-gap-coding-20261205.md)). Where do the native milliseconds go, and what grows between 25k and 404k?

**Answer: mostly host time between GPU work, not kernels.** Under light tracing a 404k step is 116.9 ms (98–107 ms untraced on the same boot). Both GPUs are idle for 56.3 ms of it, one GPU works alone for 42.7 ms, and both work together for only 17.9 ms. GPU kernel time is 78.4 GPU-ms per step summed over the two GPUs, only 7 GPU-ms more than at 25k. The largest single block is the per-layer expert acquisition on the host (`res_acquire`, 1.08 ms per layer, 43.3 ms per step) while both GPUs wait. 14.2 ms of that is **852 `cudaFree` calls per step**, all from the native `ds_free` (evicted expert slots use `cudaFreeAsync`, ~9 per step): each layer's `capacity()` check releases about 21 pooled transient buffers to make room in the expert cache, and the next layer's attention allocates about 12 of them again (490 `cudaMalloc` per step in attention). At 25k the same churn costs 485 frees per step. Context-scaled kernels grow by only 3.7 GPU-ms per step (indexer scoring 0.58 → 3.36 ms, top-k +0.9 ms). The attention phase runs on the owner GPU only (27.4 ms per step of wall time). Expert fetches rise from 4.5 to 29.9 per step (0.11 → 0.75 per layer) even on code, but their copies mostly overlap other work.

Premise correction: the 25k C6 step is not ~40 ms. On the `edit_scaling.py` fixture it is ~85 ms untraced (89.4 ms traced) and verifies ~63 rows (lookup proposals 28–46 plus learned drafts ~35). The 404k coding step verifies ~41 rows (6.4 base plus ~35 drafted) and takes ~101–105 ms. 25k commits ~41 tokens per step against 27.6 at 404k.

## Method

- Image `ds4-flash-rs:latest` (`dc75087`, `sha256:e5e1c374…`), harness `production.env`, `NO_RESTORE=1`, plus `DS4_NVTX=1` (NVTX ranges) and `DS4_STEP_TIMING=1` (host draft/forward/finish averages per 256 steps). GPUs 1 and 2 at 600 W. GPU core-dump environment as in the gap report (`core-compose.yml`), but the driver disables core dumps under CUPTI (`CUDA coredump is not supported with other developer tools`), so these boots could not have produced a core. Kernel Xid count stayed at 11, no fault, no core, all requests valid.
- **Boot 1** (`run.sh`): engine under `nsys launch` via `benchmarks/harness/nsys.yml` (CUDA, NVTX, OS runtime, CUDA backtraces for memory and sync calls). Cold coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`, 213.6 s), then `long_decode.py --histories results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 6` with 6 s captures 3 s into waves 2 and 4. Then `edit_scaling.py --clients 6 --waves 6 --vary 7` (25k) with captures in waves 2 and 4. Then `long_ctx_decode.py --words 127000 --waves 3` (404k essay, new contexts) with a capture 8 s into wave 1.
- **Boot 2** (`run2.sh`, `nsys-light.yml`): the same coding and 25k sequence with **CUDA + NVTX only** (no backtraces, no OS runtime). Boot 1's backtraces added time to every allocator and sync call: the 404k step was 132.2 ms per step in boot 1 and 116.9 ms in boot 2. **The tables below use the boot 2 captures**; boot 1 numbers are in the raw files and agree in direction.
- Steps are counted from `gather_embed`, which runs once per target pass on each GPU. Two cross-checks agree: `route_topk_kernel`/40 and Engram `apply`/2. Attribution uses the new `benchmarks/harness/analysis/nsys_families.py`: kernel families, NVTX range at launch, host time per range, H2D/P2P copies by size, both-GPU-idle windows split by what the engine thread was doing, and per-layer phase windows.
- **Tracing cost.** With `nsys launch` attached but no capture running, waves ran 256–283 tok/s (98–109 ms per pass) against 275.6–278.9 in the gap report. Captured waves ran at about 117 ms per step. Per-call allocator times were the same with and without backtraces (`cudaFree` 16.6 / 17.4 µs, `cudaMalloc` 22.0 / 22.8 µs), so those rows are real costs. The rest of the light-trace inflation (~12–15 ms per step) sits on the ~35,000 cheap API calls per step (event record/wait, launches). Read event-API rows as upper bounds. Outputs matched the gap report's A1 hashes in every wave of both boots, so tracing did not change the arithmetic.
- **Host CPU profile: not measurable.** `kernel.perf_event_paranoid` is 4 and there is no passwordless sudo, so `perf_capture.sh` cannot run. Nsight CPU sampling inside the container (`--sample=process-tree --backtrace=dwarf`, with `SYS_ADMIN`) was refused with `does not allow enabling CPU profiling`. Those "-cpu" / "-w4" captures are therefore CUDA-only repeats. Host time is attributed through NVTX ranges and CUDA API intervals instead.
- **Analysis fix.** With `--cudabacktrace`, nsys records each backtraced call twice: an outer `cudaFree` row and an inner `cudaFree_v3020` row with the same correlation id. `nsys_gap_api.py` therefore double-counted those calls in gap time. It now keeps one row per correlation id. Earlier gap tables that used backtraces (`p36`, `p38`) may overstate allocator and sync time by up to 2×.

## Step time and rows

| | 25k C6 code edits | 404k C6 coding | 404k C6 essay (boot 1) |
|---|---:|---:|---:|
| Step, light trace (ms) | 89.4 / 82.2 | 116.9 / 116.9 | 83.3 (full trace) |
| Step untraced, same boot (ms) | ~85 (draft 6.1 + forward 77.4 + finish 1.7 + scheduling) | 98–107 per pass (draft 7.3–9.0 + forward 81–90 + finish 1.4) | ~70 (draft 7.4–8.6 + forward 60–66 + finish 1.0) |
| Sessions per step / base rows / drafted rows | 5.5 / 28–46 / ~35 | 4.9–5.5 / 6.4 / 34–38 | 5.5–6 / 5.5–6 / 35–39 |
| Tokens committed per step | ~41 | 27.6 | ~9.5 |
| Waves (tok/s) | 456–497 upstream | 256–283 aggregate | 133–141 aggregate |

The essay row is not comparable with production essays. The six essay contexts were primed after the coding sessions on a traced boot, and the waves measured 133–141 tok/s against 171–177 in the gap report.

## Attribution: ms per step, light trace (boot 2)

| | 25k | 404k coding | Δ |
|---|---:|---:|---:|
| **Step** | **89.4** | **116.9** | **+27.5** |
| Both GPUs busy | 19.0 | 17.9 | −1.1 |
| GPU 1 alone / GPU 2 alone | 14.5 / 18.9 | 19.1 / 23.6 | +9.3 |
| **Both GPUs idle** | **37.0** | **56.3** | **+19.3** |
| Phase windows: attention (owner only) / MoE / between phases | 23.0 / 51.6 / 14.9 | 27.4 / 73.9 / 15.6 | +4.4 / +22.3 / +0.7 |
| *GPU kernel time (sum of both GPUs)* | | | |
| Experts `project` (expert GEMV) | 35.8 | 38.1 | +2.3 |
| Other MoE kernels + router + descriptor build | 4.2 | 3.9 | −0.3 |
| Dense `mx_project`/`mx_sum`/`stable_dot` (+TP wire, shared expert) | 17.9 | 19.4 | +1.5 |
| Attention core `fast_*` | 5.8 | 5.4 | −0.4 |
| Attention flash/sparse `attend` | 0.8 | 0.9 | +0.1 |
| Attention q/kv prep, gathers, compressor | 1.6 | 1.6 | 0 |
| **Indexer scoring** (`score_mma_keys`) | **0.6** | **3.4** | **+2.8** |
| Indexer top-k/select (incl. cub top-k) | 1.9 | 2.8 | +0.9 |
| Residual / hyper-connections | 2.3 | 2.3 | 0 |
| Head, sampling, drafter kernels, Engram | 0.7 | 0.8 | 0 |
| **All kernels** | **71.4** | **78.4** | **+7.0** |
| *Engine-thread host ranges* | | | |
| `res_acquire` (expert acquisition, GPUs idle) | 25.1 | 43.3 | +18.2 |
|   of which `cudaFree` (calls) | 7.8 (485) | 14.2 (852) | +6.4 |
|   event record/wait/query/create/destroy | 6.9 | 12.7 | +5.8 |
|   `cudaMemGetInfo` | 3.1 | 3.6 | +0.5 |
|   host code | 6.8 | 12.0 | +5.2 |
| `res_wait` (route read-back, `cudaEventSynchronize` per layer) | 21.0 | 17.6 | −3.4 |
| `attention` host range | 17.8 | 25.3 | +7.5 |
|   of which `cudaMalloc` (calls) | 5.6 (262) | 11.0 (490) | +5.4 |
| `res_launch` | 4.3 | 7.0 | +2.7 |
| *Both-GPUs-idle windows, by engine-thread activity* | | | |
| `cudaFree` | 8.0 | 15.0 | +7.0 |
| Host code, no CUDA call | 8.5 | 12.2 | +3.7 |
| `cudaStreamWaitEvent` + `cudaEventRecord` | 5.5 | 10.8 | +5.3 |
| Next kernel launched, copy engine busy | 5.0 | 4.8 | −0.2 |
| Next kernel launched, waiting (event dependency) | 4.6 | 4.5 | −0.1 |
| `cudaMemGetInfo` / `cudaEventQuery` / `cudaMalloc` / `cudaMemcpy` | 1.5 / 1.0 / 1.0 / 0.6 | 1.9 / 1.7 / 1.6 / 1.1 | +2.4 |
| Launch-to-start latency | 0.9 | 1.5 | +0.6 |
| *Expert fetches (13.3 MB each)* | | | |
| Per step: H2D async + H2D sync (`ep_groups`) + P2P GPU 1→2 | 2.0 + 0.1 + 2.4 = **4.5** | 8.5 + 1.3 + 20.2 = **29.9** | ×6.6 |
| Per layer | 0.11 | 0.75 | |
| Copy-engine time | ~1.1 ms | 7.2 ms (232 µs each; sync H2D 432 µs) | |
| Kernel launches per step (GPU 1 / GPU 2) | 1,984 / 2,602 | 2,041 / 2,997 | |

Shares of the 404k window: GPU 1 busy 31.6%, GPU 2 35.4%, one GPU alone 36.5%, both idle 48.2% (41.1% counting copy engines). At 25k: 37.5 / 42.4 / 37.3 / 41.4%. Within GPU-busy time at 404k, `project` is 50% / 47%, dense 25% / 24%, attention 9% / 11% and indexer 8% / 8% (GPU 1 / GPU 2).

## Same table shape as the round-38 profile

| | `p38` (round 38, 6 × 400k essays, async transients on) | 404k coding (light, this run) | 25k C6 (light, this run) |
|---|---|---|---|
| GPU busy, each GPU | 35–42% | 31.6% / 35.4% | 37.5% / 42.4% |
| GPU idle gaps > 20 µs, both GPUs summed, 6 s | 7.1 s | 7.90 s | 7.06 s |
| Waiting on the other GPU (kernel already launched) | 2.66 s | 1.60 s | 2.00 s |
| Host code | 1.6 s | 1.84 s | 1.82 s |
| Launch latency | 1.0 s | 0.59 s | 0.43 s |
| `cudaFree` / `cudaMalloc` in gaps | gone | 1.56 / 0.25 s | 1.07 / 0.15 s |
| `cudaMemGetInfo` | 0.45 s | 0.26 s | 0.28 s |
| Event record + wait in gaps | — | 1.16 s | 0.79 s |
| Expert fetches per 6 s | 3,654 uploads at 232 µs | 506 H2D (440 at 232 µs, 66 sync at 432 µs) + 1,048 P2P at 232 µs | 146 H2D + 161 P2P |
| Largest dependency waits | dense-input handoffs (131 µs), peer collect (114 µs) | `mx_sum`→`prepare` after the other GPU's `mx_sum`, peer expert fill (`P2P 13.3 MB`), 0.2–1.2 MB handoffs | same |

`p38` ran with `DS4_ASYNC_TRANSIENTS=1 DS4_RESERVE_ON_FAIL=1`, which took allocator calls out of the gaps. Both settings were rolled back in round 39 (the first was unsafe), so the reclaim/re-allocate churn is back in production. It is the main difference from `p38`.

## Answers to the specific questions

**(a) Indexer cost against context.** Per launch, `score_mma_keys` (fp8 MMA mode, `DS4_DECODE_INDEX_MMA=1`) goes from 10.3 / 13.2 µs at 25k to 100.3 / 45.5 µs at 404k (GPU 1 layers / GPU 2 layers). Per step, scoring goes from 0.58 to 3.36 ms and top-k/select from 1.90 to 2.83 ms. The whole indexer is 6.2 ms of owner-only GPU time per 404k step (5% of the step). The attention core (`fast_*`, `attend`) does not grow with context: it reads only the selected keys plus the window. Kernel time explains 3.7 ms of the 404k growth, so the FP32-versus-fp8 indexer question is now second order: even a 2× faster indexer saves ~3 ms.

**(b) Owner-only attention.** Yes. Every attention phase runs on the layer's owner while the peer idles: 27.4 ms of wall time per step (686 µs per layer), with 22.5 ms of GPU work inside, all on one device. Only the MoE phase uses both GPUs, and inside its 73.9 ms window each GPU is busy about 30% of the time.

**(c) Misses per step on code.** Not few: 29.9 expert fetches per 404k step (0.75 per layer), against 4.5 at 25k and 32.1 on 404k essays. GPU 2 takes 20.2 per step from GPU 1 over P2P. GPU 1 uploads 8.5 per step from the host. GPU 2 adds 1.3 synchronous host uploads per step in the early cold-expert path (`ep_groups`, 432 µs each). The code-tuned pinned set does not prevent misses at 404k, because six 404k KV caches leave less cache room (free VRAM fell to 140 MiB on GPU 1). The copies overlap other work: "copy engine busy while both GPUs idle" is 4.8 ms at 404k against 5.0 ms at 25k, where it is mostly dense handoffs. Each miss still costs host bookkeeping in `res_acquire`, and through `capacity()` it drives the transient reclaim below. The server log shows the trade directly: `MoE allocation OOM resource=pooled-scratch ... evicted_slots=13|59 recovery=retry`.

**(d) Per-layer host syncs.** Per 404k step: 40 route read-backs (`res_wait`, one `cudaEventSynchronize` per layer, 17.6 ms with the GPU still running the router and attention), 161 small pinned H2D syncs in attention (0.36 ms), 852 `cudaFree` calls (each an implicit synchronization, 14.2 ms, all inside both-GPUs-idle windows), and 120 `cudaMemGetInfo` calls (3.6 ms). Between router completion and the expert launch the GPUs have nothing queued. `res_acquire` (1.08 ms per layer) is therefore on the critical path in its entirety.

## What vLLM does differently

| Native cost at 404k (ms per step, light trace) | vLLM recipe |
|---|---|
| `res_acquire` 43.3 + `res_wait` 17.6: the host reads routes, acquires slots, reclaims transients and fills misses every layer | CPU experts for non-resident routes and a static expert layout; no per-layer host acquisition; routing stays on the device inside the graph |
| 852 `cudaFree` + 490 `cudaMalloc` per step | Static memory: KV and activations are pre-allocated; graph replay allocates nothing |
| 5,038 launches and ~30k event calls per step; host code 12.2 ms in both-idle windows | `FULL_DECODE_ONLY` CUDA graphs (capture sizes up to 36): one replay per step |
| Attention phase owner-only: 27.4 ms wall, 22.5 ms on one GPU | Tensor-parallel attention on both GPUs (latent KV on both ranks), FlashMLA sparse decode |
| Indexer 6.2 ms per step (fp8 MMA scorer + top-k on the owner) | fp8 indexer MMA + `topKperRow` kernels inside the graph, split across TP ranks |
| Drafter 7.3–9.0 ms per step on the host clock (drafter kernels 0.7 ms) | DSpark k=5 drafting inside the decode graph |
| Expert GEMV 38.1 GPU-ms per step, split by expert ownership | EXL3 experts TP-sharded on both GPUs |

## Ranked levers (ms per untraced 404k coding step, starting from ~101 ms; target ~66)

1. **Stop the per-layer reclaim/re-allocate churn during decode** (a decode transient arena that `capacity()` cannot reclaim, or decode-time `capacity()` evicting LFU slots instead of freeing pooled transients). This removes ~850 `cudaFree`, ~500 `cudaMalloc`, most of the ~12.7 ms of per-free event bookkeeping in `res_acquire` and part of the 120 `cudaMemGetInfo` calls. On the critical path that is `cudaFree` 15.0 + event calls ~5 (untraced, half of the traced 10.8) + `cudaMemGetInfo` ~2 + `cudaMalloc` in idle windows 1.6. **Estimate 15–22 ms per step at 404k (~+18–28% tok/s) and 8–12 ms at 25k.** Caveats: five allocator-only cuts were flat on 400k essays in rounds 34–36, including `DS4_RECLAIM_MIN_MIB=32`, which protects only buffers under 32 MiB, while 404k indexer and score transients can be larger. The arena also takes the "floating" room that misses currently borrow, so misses may rise above 30 per step. The arena size has not been measured; run `DS4_ALLOC_TRACE=1` first. The cheapest probe is `DS4_RECLAIM_MIN_MIB=64|256` and `DS4_LAZY_CAPACITY=1` on this coding fixture as an A/B/A. The graph design's arena (stage A of `docs/decode-step-graphs-2026-12-05.md` on `experiment/decode-step-graphs`) is the same object.
2. **Overlap the owner-only attention phase** (two-home decode or a per-home host thread on the routing-free attention and dense segment, stages B–C of the graph design). The peer currently idles through 27.4 ms of attention wall time per step. **Estimate 10–14 ms** if two homes' attention phases overlap (half of the attention wall time). That is not feasible before lever 1, because the single host thread is the bottleneck: `DS4_HOMES=2` lost 11–13%. vLLM gets the equivalent through TP attention, which native cannot copy without a KV mirror (`DS4_DECODE_TP=1` lost 20% from the cache room the mirror took).
3. **Shrink `res_acquire` host code** (12.0 ms per step at 404k, 6.8 at 25k: route compaction, LFU touches, miss bookkeeping for 0.75 fetches per layer). This means device-side acquisition with the existing GPU slot table and only true misses on the host. **Estimate 5–8 ms.** The sync-free and CPU-expert variants (rounds 36–38) were flat or worse, so this needs a new design, not those flags.
4. **Drafter host time**: 7.3–9.0 ms per step against 0.7 ms of drafter kernels. Batch the drafter's per-position loop or capture it (it is routing-free). **Estimate 3–6 ms.**
5. **Full-step graphs, after 1–4**: what remains is launch latency 1.5 ms, host code between phases and event calls. **Estimate 5–10 ms** only with in-graph or per-layer miss handling and device-side routing, because each layer still has a route read-back and 0.75 misses. The prototype segment saves 0–2%.
6. **Expert-fetch balance**: GPU 2 takes 20.2 of the 29.9 fetches per step from GPU 1. More cache room on GPU 2 (head and KV placement) or a better-balanced pinned set. **Estimate 2–4 ms direct**, more if it also cuts the reclaims in lever 1.
7. **Indexer**: 6.2 ms per step, owner-only. A faster top-k (vLLM's per-row kernel) plus scorer tuning. **Estimate ≤2–3 ms.** Low priority.

Levers 1, 2 and 4 together (28–42 ms) would bring the step to the 60–73 ms range. These estimates are not additive with certainty: removing host time can expose dependency waits (4.5 ms per step today) and producer waits between GPUs.

## Not measurable here

- Host CPU sampling (perf, nsys CPU sampling): blocked by `perf_event_paranoid=4` without root. Host costs are inferred from CUDA API intervals and NVTX ranges.
- Exact untraced attribution: tracing adds ~12–15 ms per step on cheap API calls. The tables are light-trace measurements; untraced step time comes from `DS4_STEP_TIMING` and wave timing only.
- Arena and transient sizes per layer (no `cudaMalloc` arguments in CUPTI; `DS4_ALLOC_TRACE=1` was not run).
- Expert miss counts as engine counters: the production image has none. Counts here are 13.3 MB copies classified by size, call site and NVTX range (`res_acquire`, `ep_groups`).
- vLLM's own per-step breakdown (no vLLM capture in this session).
- GPU core dumps: disabled by the driver under CUPTI, so these boots could not have caught a fault kernel (none occurred).

## Receipts

[`results/agents/profile-coding-404k-20261205/`](../results/agents/profile-coding-404k-20261205/):
`run.sh` (boot 1), `run2.sh` + `nsys-light.yml` (boot 2), `core-compose.yml`; per capture `*.families.txt` (`nsys_families.py`) and `*.analysis.txt` (`nsys_busy`, `nsys_gap_api`, `nsys_dep_gaps`, `nsys_gaps`, kernel shapes), `range-api.txt` / `essay404k.range-api.txt` (`range_api.py`: API versus host code inside NVTX ranges), `coding404k.callchains.txt`; client output `coding.jsonl`, `b2-coding.jsonl`, `c6-25k.jsonl`, `b2-c6-25k.jsonl`, `essay.jsonl`, primes `*.prime.jsonl`; server logs with timestamps and `step-timing` lines (`server-ts-boot1.log`, `server-ts-boot2.log`), `metrics*.jsonl`, `meta*.txt` (power, Xid before/after, env), `profile*.vram`. The `.nsys-rep` files (72–103 MB each) and the regenerable `.sqlite` exports stay on the workstation in that directory and are not committed (one exceeds GitHub's 100 MB limit). Regenerate any table with `nsys export -t sqlite` and `benchmarks/harness/analysis/nsys_families.py`.
