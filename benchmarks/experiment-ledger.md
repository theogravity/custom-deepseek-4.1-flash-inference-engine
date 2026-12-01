# Experiment ledger

One row per performance or stability experiment. **Check this before proposing an experiment;** rerun a rejected one only with a new reason, and say what changed. Newest work first. "Kept" means the setting is in the recommended TP2 profile unless noted. Throughput is aggregate tok/s from `tools/edit_scaling.py` (`upstream_tok_s`, six measured waves); TTFT is from `tools/cold_prefill.py` on a fresh server after one ~11k warm-up. All runs: 2× RTX PRO 6000 at 375 W.

Acceptance rule (from 2026-11-27): keep a change that gains on some metrics and is flat (inside the control spread) on the rest; reject only if it is net-flat or something regresses beyond noise. Always bracket a candidate with controls from the same session: this host drifted ~3.5% within one evening.

## Cold prefill, round 2 (2026-11-27)

Cold TTFT, fresh seeds. Controls per row are the runs immediately before/after. Raw: [`results/prefill/cold-round2-20261127/`](results/prefill/cold-round2-20261127/)

| Experiment | Setting | 16k | 60k (2 prompts) | 196k | Verdict |
|---|---|---|---|---|---|
| Direct peer copy of the layer-20 residual/mix (was a host bounce at 5 GB/s) | `DS4_TP2_PEER_BOUNDARY=1` | 3.25 vs 4.11/3.54 s | 11.12, 10.45 vs 12.01, 12.14 / 11.80, 11.88 s | 39.82 vs 43.06/43.85 s | **Kept** (source of the `pb-*` runs). The copy is now completed before return, see the crash fix below |
| Async pinned upload of TP2 rank-group descriptors | `DS4_RECIPE_ASYNC_META=1` (code default) | 3.10 vs 3.42/3.20 s | 11.70, 11.06 vs 11.06, 11.28 / 12.01, 10.66 s | 38.12 vs 39.21/39.42 s | **Kept**: gains at 16k/196k, flat at 60k |
| Overlap Engram gathers with GPU work in prefill | `DS4_OVERLAP_PREFILL_ENGRAM=1` | 3.38 vs 3.33/3.17 s | 11.11, 11.33 vs 11.71, 13.48 / 10.62, 10.47 s | 39.76 vs 39.68/40.50 s | Flat; left off |
| 24 rayon threads for prompt routing/Engram (was 12) | `RAYON_NUM_THREADS=24` | 3.22 vs 3.31/3.47 s | 10.63, 10.94 vs 12.10, 11.08 / 10.56, 10.40 s | 37.12 vs 40.36/40.75 s | **Kept**. Routing 92 → 78 ms/chunk |
| Counting sort of routes by expert (was a serial comparison sort per layer) | code (`sort_by_expert`) | 4 prompts: median 3.08 vs 2.98/2.88 s (samples 2.80–3.64) | 10.40, 10.66 vs 10.63, 10.81 / 10.49, 10.26 s | 37.65 vs 37.98/38.74 s | **Kept**: identical output, routing 70 → 50 ms/chunk; 16k inconclusive (first-request noise) |
| Fill rank-shard staging slabs from 8 rayon tasks (was one thread) | `DS4_TP2_PARALLEL_STAGE=1` (default) | 4 prompts: median 3.11 vs 2.96/3.03 s | 10.69, 10.45 vs 10.30, 10.59 / 10.04, 10.08 s | 37.54 vs 39.48/43.77 s | Kept (small, identical output). Did not shorten slot acquisition: the copy is bound by NVMe page faults, not memcpy |

Per-chunk host split after these (`DS4_PREFILL_TIMING=1`, 8,192 rows): ~1.15–1.35 s total; router wait (GPU attention/dense on GPU 1) ~480 ms; rank groups 245–430 ms; collect ~110 ms; routing ~50 ms; Engram 50–80 ms. Inside rank groups, 150–500 shard uploads per chunk cost ~0.9–1.1 ms each to fill (page faults from NVMe) plus ~0.35–0.5 ms of `cudaMalloc` while the cache grows. The final <128-row tail chunk costs ~650 ms because it is the first small-batch MoE step and must upload full-format experts.

Page cache: expert shards (1–46) total ~239 GB and Engram (47–48) ~110 GB, against ~230 GB usable page cache. During this session Engram was ~96% resident and expert shards 42–89%.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Engram random-access hint, i.e. keep Engram on disk and leave page cache to experts | `DS4_ENGRAM_RANDOM_READ=1` | From a dropped page cache, six cold 60k prompts each: converged 14.0 s vs 10.6 / 12.3 s controls; Engram resident 45 vs 102 / 101 GiB, experts 126 vs 124 / 126 GiB | **Rejected**: Engram gathers are synchronous; random NVMe reads cost more than readahead pollution |
| Pinned host expert tier (L2 for rank shards, LRU, direct DMA) | `DS4_EXPERT_HOST_TIER_GIB=48` (prototype, code removed) | 60k 65.6 s / 16k 9.5 s vs 14.1 / 2.4 s (prefix off); **0 tier hits**: every shard upload in a fresh process is a first use, the GPU cache never fills during one prompt; fills into new pinned memory ~4 ms/shard | **Rejected**. Would only matter for re-misses in a long-running server; revisit with a long-running benchmark |
| Preload the encoder layers' rank shards at startup | `DS4_TP2_PRELOAD_LAYERS=20` | 16k 7.48 vs 5.31 / 4.27 s; 60k 16.15, 14.63 vs 14.48, 13.09 / 11.60, 10.43 s; 196k 46.04 vs 46.59 / 40.18 s; startup +27 s (7,680 shards, 51 GB per GPU) | **Rejected**: reading 102 GB through page cache at startup evicts Engram pages |

Protocol notes: (1) page-cache state carries over between arms and dominates TTFT after anything that drops or floods it. Bracket with controls, and after such a run re-warm with a few prompts before measuring. (2) `tools/cold_prefill.py` seeds must differ per arm: the disk prefix tier survives restarts and a reused seed restores instead of prefilling. (3) The first 16k sample after start is noisy (±15%); use four samples for 16k decisions.

Profile that motivated these (60k cold, mid-prompt, 3.7 s window): neither GPU ran a kernel 55% of the time; GPU 2 was busy 16% (decoder pruning skips layers 21–39 on most chunks). Main-thread CPU with both GPUs idle 772 ms; per-layer router waits 1.24 s; host bounce of the layer-20 activation ~470 ms; TP dense peer traffic 25.9 GB / 479 ms; TP2 descriptor copies 6,350 sync calls / 708 ms.

## Prompt index selection (2026-11-28)

A late-window Nsight capture of a cold 196k prompt (round 7) put index score/select at 46–55% of GPU kernel time, dominated by cub `DeviceSegmentedRadixSortKernel` (~1.17 s of a 3.67 s window per GPU; scoring ~125 ms). Both candidates below already existed with fixture coverage but had never been qualified end to end. Fresh process per arm, random cold seeds, round-7 image. Cold columns are 16k / 60k / 60k / 196k TTFT in seconds.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Sampled-threshold exact top-512 | `DS4_PREFILL_SAMPLED_TOPK=1` | Parity hashes identical (60k, 16k, prefix tiers off). Cold 2.97 / 8.86 / 7.91 / **27.87** vs controls 2.62 / 8.71 / 7.90 / 34.24 and 2.53 / 8.50 / 7.94 / 31.74. After a C6 run: 196k 32.17, 30.29 vs 36.72, 34.81. C6 556.3 vs 552.6–554.6; C4 536.2 vs 533.0–535.6. Repro (11k fresh) 6/6 clean | **Kept**, live 2026-11-28 |
| Batched 4-query MQA index scorer | `DS4_PREFILL_BATCHED_MQA=1` | Alone: 196k 33.10 (inside control range). With sampled: 196k 26.59 / 29.21, 16k ×4 means 2.41 / 2.45 vs 2.54 / 2.46, C6 554.8. Parity identical, but it changes the prefix namespace (invalidates every stored snapshot on deploy) | Not deployed: gain over sampled alone is within noise; revisit with more 196k samples |

Finding, not caused by either flag: **cold prompts after a C6 edit run are slow**. 16k takes 7.5–9 s instead of ~2.5 s, 60k 14–17 s, and the 11k warm-up 14–54 s instead of ~9 s. Reproduced with control settings 2/2 and with the candidates 5/5. Cold A/Bs must not follow a C6 arm unless every arm does.

Cause: the page cache cannot hold the 322 GB pack in 246 GB of RAM. Measured with `fincore`: after cold prompts, Engram is 99–101 of its 104 GiB resident and experts ~125 GiB. After one C6 run, Engram drops to 23–27 GiB and ~70 GiB of the cache ends up free. The next prompts read Engram rows back as random NVMe reads. With free RAM at the start (87 GiB) a C6 run evicted nothing. The slowdown is the warm-server first-prompt slowdown below: production decodes between long prompts.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Re-charge cached pack pages to the live container's cgroup at startup (drop and re-read every resident run). After a restart, `system.slice` held 230 GiB of file pages charged to dead cgroups and 0 to the running container | `DS4_PAGECACHE_ADOPT=1` (prototype, code removed) | Ownership moved (container 227–230 GiB, ~20 s at startup, synchronous). C6 still dropped Engram 101 → 27 GiB; 16k after C6 8.4 / 9.0 s, 60k 15.6 s. A background variant lost ~60 GiB while it ran | Rejected: the dead cgroup was not the cause |
| Lock the Engram tables (103 GiB) with `mlock` from a background thread | `DS4_ENGRAM_MLOCK=1` + `ulimits: memlock: -1` | Engram stays at 103 GiB; C6 drops experts 120 → 81 GiB instead. After C6 (×4): 16k 5.2–6.4 s, 60k 12.2–12.9 s, 196k 30.3–31.7 s vs 7.5–9.0 / 15.3–16.3 / 30.9–34.7 s unlocked. Fresh state (after a cold run): 3.52 / 10.29 / 9.88 / 31.6 s vs ~2.5 / 8.5 / 7.9 / 28–31 s. First prompt after C6 is still 39–47 s either way. C6 553.6 / 552.4, repro 6/6 clean. Available RAM 233 → 128 GiB | Trade-off: helps after decode, costs ~1–2 s fresh; not deployed (decision pending) |

Next idea: prompt shards are streamed from the page cache even for experts resident in GPU slots, so the host keeps a second copy of the ~176 GiB in VRAM. Deriving prompt shards from GPU-resident full slots (shard-from-full, −2% when the page cache was warm) would let those pages go and the rest of the pack would fit.

## Prompt shards from GPU-resident experts (2026-11-29)

Residency census (`DS4_RESIDENCY_CENSUS=1`, `fincore`): routed experts total 190.5 GiB; right after a C6 decode run the GPUs hold 12,168 of 15,360 experts as full slots (151 GiB, 108 GiB of it also in the page cache) while the 3,192 host-only experts (39.6 GiB) are 2.0 GiB cached and Engram 23–27 of 104 GiB. Prompt rank shards were staged from the host for every expert, including the 79% already in VRAM; both formats cannot coexist (full ≈ 95 GiB per GPU, rank ≈ 95 GiB per GPU), so each 8k chunk re-streams ~100 GB of shards per GPU. Measured peer bandwidth between the two cards: 54 GB/s one way, 105 GB/s both ways; a 6.9 MB peer push 129 µs; a 2.2 MB strided device cut 2.7 µs.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Cut rank shards from resident full slots: own GPU by device copies on the null stream; peer GPU via a builder stream (temp shard, one peer push, events both ways) with the layer's full slots protected from eviction while its rank threads run | `DS4_TP2_SHARD_FROM_FULL=1` | Parity hashes identical; 0 byte mismatches over ~14k GPU-built shards (`DS4_SHARD_VERIFY`); repro 6/6. Warm-server means of 3 pairs, off → on: 11k 13.3 → 12.9; **16k after decode 18.1 → 10.9 s (3/3)**; 60k 17.8 → 19.2, 11.6 → 11.1; 196k 30.2 → 30.5; sequence 77.7 → 71.7 s (−8%). First chunk after decode: ~9,100 of ~11,100 shards from VRAM, tp2_ranks 7.1–9.2 → 1.4–1.9 s, chunk 12.5–14.5 → 5.0–7.5 s; Engram (5 s, NVMe rows) now dominates it | **Kept**, default, live as `tp2-round9-20261129` |

## Prompt attention host time (2026-11-29)

NVTX sub-ranges inside prompt attention (round 13, steady 196k chunks, 4.05 s window): `attn_core` (index selection, FlashInfer attention, peer mirrors) is 6.6 ms of the 7.1 ms per layer with the GPUs 84% / 72% busy; `attn_out` 0.28 ms, `attn_kv` 0.02 ms. The attention host time is launch work over GPU-bound kernels, not a blocked host; the idle share is ~1 ms per layer spread over many launches. No single lever; closed. In the same capture the rank threads' `acquire` phase (host-staged shard misses, ~34 per chunk at ~2.5 ms each) ran with the GPUs 24% busy, so prefetching the next layer's missing shards on a side stream remains the largest prompt-side item (~8%).

## Decode: two interleaved micro-batches (2026-11-29)

C6 decode profile on round 12 (NVTX): GPUs 44% / 53% busy; the host spends 1.07 ms per layer waiting for the router logits and 0.28 ms routing, with ~30 rows per step. Design: [docs/decode-pipelining.md](../docs/decode-pipelining.md). Implemented as `forward_layers_lanes`: the decode batch is split into two lanes by session; per layer both lanes' attention is queued before either lane's MoE, so one lane's router read-back overlaps the other lane's kernels.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Two-lane decode | `DS4_DECODE_PIPELINE=1` (code kept, default 0) | First run faulted (`error 719`): the peer expert staging buffer was freed after syncing only the peer stream while the other lane's collect copy on the primary stream could still read it (single-batch decode always had a step boundary in between). Fixed in `ds_moe_peer_stage` by draining both null streams before the free (kept). With the fix: no fault, **content hashes identical to the single batch (6/6 prompts)**, but **C6 479.6 tok/s vs 556** (waves 474–486 vs 550–560) | Rejected: two half batches double the per-layer fixed costs (expert groups, router syncs, peer begin/end, launches) and that outweighs the overlap at ~30 rows per step |

Reading: decode is bound by per-layer host work that scales with the number of batches, not rows. The lever is to take the host out of the per-layer loop (GPU-resident routing and expert dispatch with a host fallback only on cache misses), not to add batches.

## Prompt chunk size (2026-11-29)

Fresh-process arms on round 12 (`--chunk-size`), two per size. Larger chunks need ~1.5–2× the activation and S8B scratch memory, which comes out of the expert-shard cache: the 12k arms re-streamed ~1,000 halves on their first chunk.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| 12,288-row chunks | `DS4_PREFILL_CHUNK=12288` | 16k 9.09 / 3.19 s, 60k 12.0 / 9.1 and 9.6 / 8.4, 196k 27.2 / 27.5 s vs 8k: 16k 2.46 / 6.00, 60k 8.1 / 8.8 and 7.5 / 7.8, 196k 24.1 / 24.8 s | Rejected |
| 16,384-row chunks | `DS4_PREFILL_CHUNK=16384` | Second arm completed: 16k 4.22, 60k 10.5 / 8.5, 196k 26.3 s (no gain over 8k). First arm: 16k 2.62, 60k 9.05, then **`CUDA updating attention window failed with error 719`** with an Xid 31 (CE write fault, `FAULT_PDE`, GPU 1) on the second 60k prompt, event-ordered copies off. Same fault class as the round-6/11 peer-copy faults but on the attention window path, so that class is not unique to the TP2 copies; wide chunks have faulted before (ledger: 512-token direct-peer, staged wide batches) | Rejected: faults; 8,192 stays |

## Expert-cache capacity check: pool reclaim churn (2026-11-29)

NVTX-attributed Nsight profile of steady 196k chunks (round 11): GPUs 17% busy during the rank threads' acquire phase, 22–30% during collect, 0–7% during broadcast, and GPU 2 48% during the owner's router wait (dense work runs on the owner only). Sub-timers then split the per-chunk host cost of the expert pass: slot hits 5.7 ms, misses 84 ms (39 uploads), descriptors 2.8 ms, and **`capacity()` 238 ms**, of which `reclaim_rank_headroom` 234 ms (40 reclaims per chunk, ~6 ms each; the free-VRAM query itself 3 ms). Mechanism: the rank-shard cache grows into memory counted as reclaimable from the transient buffer pool, the pool re-allocates its buffers for the next layer, free VRAM dips under the 4 GiB headroom, and the next layer's check frees the pool buffers again (a device sync per layer).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| No pool reclaim in the prompt rank-shard capacity check (shortfalls evict a shard instead; decode keeps the reclaim) | `DS4_RANK_RECLAIM=0` (new default; 1 restores) | Parity hashes identical. Fresh-process pairs, on → off: 196k 27.17 / 27.11 → 24.87 / 23.74 s; 16k and 60k flat; steady chunk 1,045 → 957 ms (−8%), reclaim 214 → 0 ms, uploads 51 → 34 per chunk. Warm-server pair: 16k 4.40 → 4.74, 60k 13.2 / 10.5 → 12.0 / 9.7, 196k 29.3 → 27.8 s | **Kept**, default, round 12. Fresh-process 196k gate 3/3 clean |

## Static expert placement, phase 1 (2026-11-29) — [design](../docs/static-expert-placement.md)

vLLM's cold set (5,296 experts, 65.7 GiB) is copied into pinned, portable host memory at startup (30–36 s with a warm page cache); wide prompt groups then read those experts from pinned memory over PCIe instead of uploading them into slots (`DS4_COLD_PLAN`, `DS4_COLD_PROMPT=1`, S8B kernels `DS4_RECIPE_PREFILL=1`).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Cold experts read over PCIe on the main stream (serialized behind the hot group) | `c46-cold1`, tails after a six-client wave; 32k–196k with the full-slot path for every length | Correct (needles found, no faults) but far slower: tails 1k / 2k / 4k / 8k / 12.7k / 16k = 1.96 / 2.54 / 4.10 / 6.68 / 8.18 / 9.02 s vs the same image with the pinned plan but uploads 1.58 / 1.84 / 3.03 / 4.69 / 5.31 / 5.64 (both worse than round 18c's ~0.6 / 0.8 / 1.3 / 2.5 / 3.4 / 4.2: pinning 70 GB shrinks the page cache the LFU churn still depends on); 32k / 64k / 128k / 196k 24.6 / 32.0 / 56.6 / 84.3 s. The S8B GEMM over PCIe-resident weights is latency-bound and must overlap with the hot group, as vLLM's SM-budgeted side stream does | Rejected as is |
| Same, cold experts' S8B kernels on a non-blocking side stream capped at 64 CTAs next to the hot group | `c46-cold2` | Tails 1.59 / 2.43 / 3.89 / 6.48 / 8.38 / 9.23 s vs 1.64 / 2.00 / 3.05 / 4.78 / 5.52 / 5.07 with the cold set uploaded instead: no overlap gain. An 8,192-row chunk showed 2,471 cold layer-experts (16 GB per GPU) taking ~3 s on the side stream — ~5 GB/s effective: GEMM tile loads over PCIe are latency-bound regardless of stream placement | Rejected; DMA staging ring next (the copy engine streams pinned memory at PCIe rate, the kernels then run from VRAM) |
| Phases 1–3 together: pinned static hot set (10,064 experts, 62.4 GiB per GPU, loaded in 36 s), cold experts DMA'd from pinned memory into a 256-slot VRAM ring on a copy stream and run with S8B from VRAM on the side stream, full-slot path for every prompt length, vLLM's 34% cold plan | `c46-cold4`, `DS4_HOT_PIN=1 DS4_COLD_PROMPT=1 DS4_FULL_TAIL_ROWS=524288 DS4_MOE_CACHE_GIB=82`, live server after a six-client wave | **Zero expert uploads** per chunk (2,420 cold layer-experts per 8k chunk staged through the ring); tails 1k–16k 0.59 / 0.89 / 1.48 / 2.57 / 3.44 / 4.04 s (= round 18c, now independent of the page cache); 32k 7.2 s (TP2 after decode 9.5–10.3) but 64k 12.9, 128k 25.0, 196k 37.7 (TP2 9.8–10.9 / 18.0 / 26–27): an 8k chunk is 1.54 s = attention 111 + router/dense wait 443 + routes 58 + Engram 99 + experts ~735 ms, the expert phase dominated by 16 GB per GPU of cold DMA; correct outputs, no faults, decode after 461 tok/s | Mechanism works; the 34% cold share is too large for us — local plan (18% cold) next |
| Local plan from our own counts (`tools/make_plan.py`, 4,300 coldest experts = 0.08% of decode and 0.27% of prompt routings; hot set 11,060 = 68.5 GiB per GPU, loaded in 45 s) | `plans/cold-local.json`, `c46-cold5` | Boot: a 2,760-expert plan left ~3 GiB of cache room and a wide draft group ran out of evictable slots ("no evictable expert slot") → eviction shortfalls made non-fatal, plan widened to 4,300. Live server after a six-client wave: tails 0.66 / 1.43 / 1.66 / 2.63 / 3.28 / 3.68 s; 32k 6.08 (TP2 after decode 9.5–10.3), 64k 10.75 (9.8–10.9), 128k 20.77 (18.0), 196k 32.19 (26–27); decode wave after 508 tok/s (455–470); zero uploads, ~470 cold layer-experts per 8k chunk through the ring. An 8k chunk: 1.25–1.38 s, expert phase ~550 ms vs TP2's ~300: the peer ships rows × H (~500 MB) back every layer | Better ≤64k and for decode after prompts; 128k–196k still behind |
| Peer pre-reduces its rows per token before the collect (batch × H crosses instead of rows × H; deterministic, K-sum order changes) | `DS4_PEER_REDUCE=1`, `c46-cold6`, same plan | Tails 0.63 / 0.99 / 1.60 / 2.50 / 3.14 / **3.31** s; 32k **5.54**, 64k **9.53**, 128k 17.83, 196k 27.90 s (TP2 after decode: 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27); decode wave after 502 tok/s; 8k chunk 1.10 s (expert phase ~500 ms); correct, no faults | Break-even at 196k after decode, better below |
| Same, fresh process (cold.sh, 2 pairs vs round 18c) | `c46-cold6` | 16k 2.6 / 6.1 vs 4.7 / 4.6 s; 60k 8.5, 8.3 / 11.7, 8.9 vs 9.4, 8.7 / 9.0, 8.0; 196k 27.6 / 27.6 vs 25.3 / 24.7. The slow second-arm 16k / 60k is Engram: the 147 GB hot-set load evicts the Engram tables from the page cache and the first prompts read them from NVMe (`engram_ms` 440–570 per chunk) → startup loads now drop their checkpoint pages (`c46-cold8`) | 196k fresh +10% |
| Nsight capture 45 s into a profiled 196k prompt on the static layout | `c46-cold8`, `DS4_NVTX=1` | The 6 s window held no kernels, only 2,244 host-to-device copies (15 GB) and slot-table updates. Misread at first as draft-expert thrash; it was the **startup hot-set load** still running: under Nsight the uploads run at ~5 GB/s per GPU, `/health` answers before the model is loaded, so the capture started during the load and the "profiled prompt" (68–102 s) mostly waited for it. Drafter experts were pinned anyway (harmless) | Profiling protocol fixed: wait for `serving` in the log before the warm-up |
| Drafter experts pinned on both devices (5 GiB each), plan 4,900 cold (0.17% of decode, 0.54% of prompt routings), cache 80 GiB | `c46-cold9`, live server after a six-client wave | Tails 0.66 / 1.00 / 1.57 / 2.58 / 3.22 / 3.53 s; 32k 5.97, 64k 10.22, 128k 18.97, 196k 28.54 s; decode wave after 496 tok/s — same as `cold6` within noise (the thrash the profile saw was mostly induced by profiling); 8k chunk 1.13–1.19 s, expert phase ~515 ms vs TP2's ~300 | Still +5–8% at 196k |
| Nsight capture of steady 196k chunks on `c46-cold9`, production stopped, capture gated on `serving` (the three earlier captures ran next to the live production container and recorded its VRAM-starved hot-set load) | 5.8 s window ≈ 100 MoE layers | GPUs busy only 39% / 31% (kernels) + 14% / 13% (copies); per layer the host spends 17 ms in `ep_groups` with the GPUs half idle because the full-slot path runs **~95 S8B groups per device per layer** (`MAX_GROUP_ROWS`-sized groups, ~8 launches + a descriptor upload each) where TP2 runs ~12 groups of 2,048 rows; S8B `dof_gemm` 6.8 / 7.5 ms per layer per device, attention 2.3 ms, dense CUTLASS 2.0 / 1.1 ms; peer traffic 412 MB 0→1 and 237 MB 1→0 per layer at 51–54 GB/s (x + reduced sums + TP-dense, same as TP2's), cold ring DMA 137 MB per layer at 46 GB/s. The expert phase is launch-bound, not copy-bound | Next: one group per device per layer for the S8B path (grouping does not change its arithmetic) |
| One S8B group per device per layer on the static layout (`c46-cold10`) | live server after a six-client wave | Tails 1k–16k **0.33 / 0.41 / 0.73 / 1.29 / 1.76 / 2.32 s** (round 18c ~0.6 / 0.8 / 1.3 / 2.5 / 3.4 / 4.2); 32k **4.49**, 64k **8.44**, 128k **16.38**, 196k **24.95 s** (TP2 after decode 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27); decode wave after 487 tok/s; 8k chunk ~1.05 s with the expert phase down to ~120–130 ms (router/dense wait 475, attention 110, Engram 55); correct, no faults, zero uploads | Beats the TP2 path at every length after decode |
| Same, fresh process (2 pairs vs round 18c) and C4 / C6 | `c46-cold10` | Fresh 16k 2.1 / 2.3 vs 4.4 / 4.3 s; 60k 7.5, 7.5 / 7.8, 7.6 vs 9.0, 7.9 / 8.9, 8.5; 196k 24.6 / 24.8 vs 25.0 / 23.9 — equal or better. **But decode C4 522 / C6 534 tok/s vs 605 / 574.** Bisect (C4, 4 waves each): pinned hot set + cold plan with TP2 prefixes and `DS4_RECIPE_PREFILL=0` → 605 (pinning is free); `DS4_RECIPE_PREFILL=1` alone with TP2 prefixes and no plan → 520; pool-slack accounting in `capacity()` and unmapped pinned memory changed nothing. The recipe flag is part of the prefix tier's cache key, so those runs restored the 25.6k prefixes from entries earlier full-path runs had stored: the C4 edit outputs differ from every TP2-based run (0 / 4 hashes), draft acceptance 0.82 vs 0.86 → fewer tokens per step. The full-slot prompt path's KV is numerically different enough to cost ~14% decode on this benchmark; whether that is drift (sum order, S8B width) or a defect is being checked with a same-prompt greedy comparison | Open — blocks deployment |
| Static layout numerics bisect (same 6.2k-token prompt, greedy 400 tokens, prefix tier cleared, each arm a fresh boot; `qcmp.py` vs the TP2 output) | `c46-cold14`–`c46-cold16` | Bit-identical to TP2: full-slot S8B prompt path without a plan (`project4`), with S8B at full width (`s8bnored4`), with peer pre-reduction (`s8bred4`), and **cold plan loaded without the hot pin** (`planOnlyPinnedUpload`: cold experts uploaded from the pinned copies during prompt and decode). Diverging after 127 identical characters (same point every time): the full static config (`qual-full-1`), small groups, whole groups, plan + hot pin with `DS4_COLD_PROMPT=0` (`pinNoCold`), and hot pin with cold uploads forced from the checkpoint (`pinMmapUpload`). So the S8B width, the peer reduce, the ring and the pinned cold copies are exact; the hot-set preload (`load_hot_set`) is the sole source. Next: byte-verify the preloaded slots (`DS4_HOT_VERIFY`) and preload without the pin flag (`DS4_HOT_PIN=2`) | Open — blocks deployment |
| Static layout numerics, continued | `c46-cold16` | Preloaded slot bytes verified against fresh uploads: 1,046 of 10,460 checked, 0 mismatched. Preload without the pin flag (`DS4_HOT_PIN=2`) diverges identically. All seven preload + full-path arms are byte-identical to each other; preload + TP2 prompt path and preload + host-side decode dispatch each give a third and fourth output. So the data is right and the result depends on what is resident when the request runs, not on the static layout code. A warm production-config server (one 7.3k-token request first) also differs from the fresh baseline (common prefix 158 chars). Fresh-boot bit-identity was the wrong yardstick; still open: why residency changes the arithmetic | Open — investigating |
| Residency matrix on the fixed build | `c46-cold19` | Four output classes for the same greedy request, each reproduced exactly across runs and configs: fresh boot (TP2 config, with or without zero-filled transients, full-slot S8B path, plan without preload) = class A; **warm production-config server** (one other request first) = preloaded hot set with the legacy `project` prompt kernels (`DS4_RECIPE_PREFILL=0`) = class B; preloaded hot set with the S8B prompt kernels (the static layout, pinned or not, whole or small groups) = class C; static layout with host-side decode dispatch = class D (shares 799 chars with C). `DS4_TP2_SHARD_FROM_FULL=0` changes nothing (a 6.2k-token prompt never builds rank shards: it runs the full-slot tail path). No `resident skip` in any run. So production itself answers as class B, not A; the static layout differs from warm production only by the prompt kernel family. Next: same-process test (fresh request, then the same request with the prompt KV restored from the prefix tier) to tell prompt-side from decode-side arithmetic | Open — investigating |
| Same-process prompt reuse | `c46-cold19` | Fresh boot, request → class A; the same request again on the now-warm server with the prompt KV restored from the prefix tier (6,208 of 6,210 tokens reused) → **class A again**, byte-identical. Decode arithmetic therefore does not depend on residency; the prompt-phase computation does (a fresh prompt that uploads ~60 GiB of experts while it runs takes ~30 s, a resident one ~2 s). Same kernels, same descriptors, same bytes, different result → a timing-dependent ordering somewhere in the prompt path (dense/attention peer transfers or expert kernels), not a numerics property of either layout. Next: `DS4_DEBUG_SYNC=1 DS4_GPU_DISPATCH_SYNC=1` on a fresh and a preloaded run — if both collapse to one class, the race is confirmed and the stage list localizes it | Open — investigating |
| **Residency question resolved** | `c46-cold19`–`c46-cold21` | Layer-boundary syncs and `CUDA_LAUNCH_BLOCKING=1` change neither class, so there is no race. Per-layer activation checksums: attention in layer 0 is identical in the fresh and the preloaded run; the layer-0 **MoE output already differs** (sums −6.0498e4 vs −6.0507e4). Per-group launch trace of layer 0: the fresh run launched only the decode groups (6 rows) through `run_group` — its prompt went through the **TP2 rank-shard path** because no expert was resident in full format yet (`tp2::eligible` prefers full slots only when they are there); the preloaded run ran 271 full-slot groups of 256 rows (legacy `project` kernels, 16-row jobs, split-K 8). Three kernel families, three legitimate fp results: TP2 shards (class A, fresh boot), full-slot `project` (class B, warm production), full-slot S8B (class C, static layout). None is a defect; a warm production server is already class B. Conclusion: the prompt-path kernel family, not residency per se, decides the arithmetic; the earlier decode comparison against KV from a fresh-boot TP2 baseline compared different arithmetic. Decode is now being re-measured warm-vs-warm (`dab.sh`, prefix tier cleared per arm, ABAB) | Closed (no defect) |
| Decode A/B, equal state (`dab.sh`: prefix tier cleared per arm, 7 waves C4 then C6, median of waves 2–7) | `c46-cold21`, `tp2-round18d` | Production config on the current source: C4 471 / 480 / 485, C6 461 / 486 / 465 (three rounds). Production image 18d, same protocol: 484 / 475. **Static layout: C4 503 / 503, C6 547 / 542** (two rounds). So with equal starting state the static layout decodes 4–5 % faster at C4 and 13–17 % faster at C6, and the current source is not slower than 18d. The historical 605 / 574 were measured with the shared `~/.cache/ds4-flash-rs/prefix` tier (1,707 entries, 64 GiB) already holding the benchmark prefixes; the earlier "522 vs 605" compared a static arm whose prefix namespace was empty against a baseline that restored stored prefixes. Open: why the stored prefixes decode ~25 % faster than freshly computed ones (`dab3.sh` reruns both arms against the persistent directory) | Static layout faster; investigating the 600 gap |
| The 600 gap explained; raw decode A/B | `tp2-round18d`, `c46-cold21` | 18d against the persistent prefix directory: 601 / 572 (the historical numbers); the static layout against it: 518 / 538 (its prefix namespace is separate, so it computes fresh KV). Per-row comparison of the 18d runs: with the stored prefixes the model writes 1,261 bytes of reasoning and 3,738 bytes of code per edit, with fresh prefixes 2,044 and 3,036 — the stored-prefix continuations are code-heavier and draft at far higher acceptance. The gap is output text under a different arithmetic class, not engine speed. **Raw decode without the drafter** (`DS4_DRAFTER=none`, equal state): production config 328.4 / 359.7, static layout **337.5 / 391.8** (+3 % C4, +9 % C6). The static layout has no decode regression on any equal-state measurement | **Kept — proceed to the 196k gate** |
| **Round 19 gate and deployment** | `tp2-round19-20261129` (= `c46-cold21`, source `HEAD`) | Ten fresh-process cold ~196k requests: 10 / 10 clean (no Xid), all needle checks passed, first token 26.05–26.7 s (35.5 s on the first boot after the benchmark churn; round 18c measured 23.9–25.3 on a warm page cache). Deployed via `model-cli sync` + `switch`; hot set (10,460 experts, 64.7 / 65.0 GiB per GPU) and cold plan loaded, request through LiteLLM verified | **Deployed** |
| Full native vs vLLM set at GPU base state (600 W, no clock lock; CPU cap 180 → 225 W made no difference) | `tp2-round19`, vLLM recipe | Same session, same order. Decode: code edit 260 / 475 / 481 vs 253 / 497 / 547 (1/4/6 clients), 28k agentic 271 / 475 / 487 vs 269 / 484 / 546. TTFT: tails 0.28 / 0.42 / 0.67 / 1.26 / 1.82 / 2.43 vs 0.40 / 0.61 / 0.96 / 1.45 / 1.90 / 2.34 s; after decode 32k–196k 4.6 / 8.9 / 17.3 / 25.8 vs 3.7 / 6.6 / 12.0 / 16.5 s; fresh 16k / 60k / 196k / 505k 2.1 / 7.8 / 26.7 / 73.5 vs 1.3 / 4.7 / 14.9 / 38.6 s; six × 404k 335 vs 287 s. Control at the same state on the persistent tier: 18d 573 / 544, round 19 493 / 512 (stored-prefix output class, see report). Native leads only short agent-turn tails; vLLM leads long prompts 1.6–1.9x and C6 decode 12 %. Report: `reports/vllm-comparison-base-state-20261129.md` | Recorded; long-prompt path and C6 decode are the next targets |
| Long-prompt profile of the static layout (fresh 196k, `DS4_PREFILL_TIMING=1` + nsys 4 s mid-prompt) | `tp2-round19` | Per 8k chunk ~1.0–1.1 s: host sees moe 700 ms (of which router_wait 616 — waiting for the GPU), attention 160, engram 40–170, routes 50. Kernels: dev0 busy 51 %, dev1 38 %; `dof_gemm` (S8B experts) only 15 % of the window, attention ~15 %. Copies: dev0 H2D 13.3 GB (cold-expert staging, ~1,000 slots of 13 MB per 4 s at 25 GB/s), P2P 26 + 36 GB (activations: 168 MB fp32 x to the peer and the reduced output back per layer, plus TP-dense wire), copy-only time 21 % / 20 %. Idle: dev0 28 %, dev1 42 %; both fully idle 11 % (host bubbles), dev1 idle while dev0 computes 20 % (the owner alone does router, shared, Engram, residual). Inter-chunk gaps 4.4 % (one 680 ms gap = synchronous prefix store: D2H + SHA-256 + file write) | Targets: host round trip per layer, peer copy volume, owner/peer balance, async prefix store |
| GPU router on the full-slot prompt path (`DS4_GPU_ROUTER_FULL=1`) and Engram overlap (`DS4_OVERLAP_PREFILL_ENGRAM=1`), fresh boots | `c46-cold22` | 60k / 196k: control 9.27 / 25.81 s; router 8.79 / 24.49; Engram overlap alone 8.98 / 25.64 (flat: the wait moves into router_wait); both 8.56 / 24.50. Needles found | **Kept — deployed as round 20** |
| Prefix tier: disk persist (SHA-256 + file write) on a background thread | `c46-cold23` | The store at each checkpoint idled both GPUs ~0.6 s (one 640–680 ms inter-chunk gap per request plus smaller ones; 4.4 % of a 196k prompt). Fresh 60k / 196k: 8.35 / 23.78 and 8.41 / 23.66 vs 8.56 / 24.50 | **Kept — deployed as round 20b** |
| Half-precision peer staging of the S8B prompt activation (`DS4_HALF_STAGE=1`): the owner rounds x to half once (what `recipe_rows` did per group) and stages 84 MB instead of 168 MB per layer | `c46-cold24` | Fresh 60k / 196k: 8.15 / 23.68 and 8.12 / 22.87 vs 8.35 / 23.78 and 8.41 / 23.66. Output byte-identical to the GPU-router path (`halfQ` == `routerQ`). The GPU router itself (round 20) moved the full-slot prompt output class (diverges from the CPU-router static class after 333 characters: float intrinsics vs libm in the score), the same kind of difference as between the kernel families | **Kept — deployed as round 20c** |
| Whole-layer prompt group sliced at expert boundaries (`DS4_PROMPT_GROUPS=N`): the GPU starts on slice 1 while the host builds the rest | `c46-cold25` | Fresh 60k / 196k: N=1 8.11 / 22.90; N=2 8.04 / 22.69; N=4 7.96 / 22.07 and 7.94 / 22.91; N=8 7.93 / 22.06. 196k varies ±0.5 s between runs; 60k gains ~2 % | **Kept (N=4) — round 20d** |
| Collect copy on a transfer stream for prompt layers (`DS4_XFER_COLLECT`): the peer's reduced output crosses while the owner's expert kernels still run; the compact buffer is marked free on the null stream right after allocation | `c46-cold26` | Fresh 60k / 196k: on 7.82 / 21.89, off 7.90 / 22.20 (same image). No faults | **Kept — round 20d** |
| Device-side token embedding gather (`DS4_GPU_EMBED=1`): the BF16 table is pinned once at startup (1.23 GiB host RAM, 0.3–0.5 s) and each chunk gathers its rows on the GPU over PCIe; the host path converted 8192 × 5120 values and uploaded 160 MiB per chunk (37 ms host, both GPUs idle) | `tp2-round21` (= `embed2`) | New per-chunk host timers (`embed`, `engram_wait`, `engram_apply`, `move20`, `hc_attn`, `expand`, `tail`) attributed the ~88 ms per chunk previously unaccounted: embed 37 ms (pure CPU), engram_apply 22 ms and move20 23 ms (both sync points that drain the GPU queue, not real cost). Fresh 60k / 196k, same seed: control 7.78 / 21.68 s, gather 8.00 (pin inside the first prompt) / 20.82, gather with startup pin 7.49 / 20.95. 6.2k greedy output byte-identical to the `halfQ` class. Fresh profile (nsys+NVTX, 4 s at ~50k): both GPUs idle 4 % (was 32 % in the pre-round-20 profile), dev0-only busy 31 %, dev1-only 20 %, both 45 % | **Kept — deployed as round 21** |
| Fresh round-21 profile, what each GPU runs while the other idles (51 % of the 4 s window: dev0 alone 31 %, dev1 alone 20 %) | `tp2-round21` | dev0 alone 1261 ms: residual path 464 (expand 179, hc projection sgemm `Kernel2` 105, prepare 106, dense `finish` 74), TP-dense wire + x stage copies 231 (67 / 84 / 21 / 17 MB per layer), move20 50, dense GEMM path ~200. dev1 alone 814 ms: the 168 MB fp32 reduced expert output back to the owner 233 (one copy per layer at 54 GB/s, the owner waits), dense wire back 179 (67 / 42 MB), its own expert tail 98. P2P totals 24.5 GB (dev0) + 45.4 GB (dev1) per 4 s; cold-expert staging 17.7 GB H2D to dev0 plus 18.8 GB P2P to dev1 (13.3 MB slices, ~1,400 per device per 4 s). `DS4_TP_DENSE=0` is not a valid comparison: the binary refuses prompt chunks over 512 without it | Guides E (residual fusion ≈ 9 % of the window on the critical path), the collect copy and the dense wire |
| Head-parallel prompt attention off (`DS4_HEAD_PARALLEL_PREFILL=0`) on round 21, to test whether the TP-dense wire copies (≈230 ms per 4 s with the peer idle) cost more than the split saves | `tp2-round21` | Fresh 60k / 196k: 8.73 / 25.85 s vs 7.49 / 20.95 on. The split wins by 17–23 %; the wire is the price, not a lever | Rejected |
| Fused residual expand + next-branch prepare (`DS4_FUSE_RESIDUAL=1`): one kernel per token block computes the four new streams in registers, writes them once and produces the next branch input (collapse with the old mix, RMS energies, norm) in prepare's exact order; the hc projection GEMM then feeds a 64-thread `mix_update`. Replaces expand (read h + y, write h) + sgemm (read h) + prepare (read h) — one pass over h fewer. Skipped across the Engram apply (layers 1, 14), the layer-20 move and the decoder skip | `fuse1` (= `tp2-round22`) | Fresh 60k / 196k, same seed, same image: on 7.44 / 20.59 s, off 7.52 / 20.86 s (−1.1 / −1.3 %); 196k chunk 859 → 843 ms, host `moe` 689 → 660 (less owner-only GPU work to drain at the router sync). The round-21 profile had expand + `Kernel2` + prepare at 390 ms of a 4 s window with the peer idle; the fused pass removes roughly a quarter of that. 6.2k greedy output: IDENTITY | **Kept — deployed as round 22** |
| Six-client decode profile re-read for single-GPU time (round 20d trace, 4 s) | `tp2-round20d` | Both GPUs busy 31 %, both idle 10 %, **one GPU alone 59 %** (dev0 27.7 %, dev1 30.9 %; 76k / 84k intervals of ~15 µs). What runs alone: dense GEMVs `mx_project` 225 / 234 ms, `stable_dot` 136 / 114, attention (`fast_qk` + `fast_pv` + `fast_keys` + softmax) ≈ 270 / 290, indexer `score_packed_keys` 64 / 140, expert `project` 40 / 66 (split imbalance), descriptor `prepare` 27 / 30. The owner-only attention + dense phase of every layer is kernel-bound at ~30 rows, so only running two sessions' attention on two GPUs at once shortens it; the two-lane pipeline failed because it also split the expert pass (doubling the expert weight reads that bound decode) | Sizes item A (session-homed attention + one merged expert pass per layer) at up to −30 % step time at C6; the plan is in `docs/session-parallel-attention.md` |
| Session-homed attention, step 1: dense weight caches keyed `name@device` (a layer's matrices can live on both GPUs) | `home1` | No behaviour change under the layer-staged policy: fresh 60k / 196k 7.435 / 20.53 s (round 22: 7.44 / 20.59), 6.2k greedy identical to `halfQ`, 90 unit tests pass. Not deployed on its own (no effect); ships with step 2 | Kept in the tree |
| Session-homed attention, step 2: one home for all layers (`DS4_HOME=0`): `Runtime::layer` binds every layer to the home, the layer-20 activation move is skipped on the same device, and the expert partition swaps roles on layers whose pinned owner share lives on the other GPU (`primary_has` / device parity codes), so the static hot set stays valid | `home2` | Fresh 60k / 196k 7.40 / 20.64 s vs 7.435 / 20.53 layer-staged (flat; host `moe` 660 → 534 ms per chunk, total unchanged). Deterministic (two greedy runs identical) but a sibling class on the prompt path: the peer's per-token reduced sum lands in one rank slot, so swapping which parity is reduced changes the K-way sum (diverges from `halfQ` after 628 characters). Decode collects per route into rank-ordered slots, so decode arithmetic does not depend on which device computes an expert. No cold-hit change (553 per chunk both ways) | Kept in the tree, default off; quality probe pending before any home moves off the stage owner |
| Quality probe of the single-home sibling class (`DS4_HOME=0`, `quality_probe_sandboxed.py`, greedy, no thinking) | `home2` | GSM8K first 200: 197/200 = 98.5 %; HumanEval 164: 160/164 = 97.6 % — identical to the round-20d baseline (98.5 / 97.6). The swapped-parity prompt class is as good as production's | Class accepted for sessions homed off their stage owner |
| Single home (`DS4_HOME=0`) decode, equal state, same session, alternating arms (`run.sh`, 7 waves, idle host) | `home2` | Layer-staged control C4 / C6 574.0 / 544.5 tok/s; single home 577.7 / 547.0. Flat: moving every owner-only phase onto one GPU neither helps nor hurts decode, as the design predicted (the alone time moves, it does not shrink). An earlier single-home run at 03:23 (525 / 542) and the 01:45 round-20d numbers (477 / 502) were depressed by host contention (quality-probe sandboxes, builds): decode is host-launch-sensitive — only back-to-back arms on an idle host count | Flat; kept default off until step 3 |
| Single home (`DS4_HOME=0`) fresh 505k prompt with VRAM sampling | `home2` | 505,244 tokens in 70.8 s (layer-staged at base state: 73.5 s). Peak VRAM GPU 1 (the home: all KV, all 40 layers' dense weights) 86.1 GiB, GPU 2 78.5 GiB — 11.8 GiB margin on the home. VRAM is not the constraint for homing a 505k session on one GPU | VRAM gate passed |
| Six-client decode profile on round 22 with NVTX (nsys, 4 s, 507 tok/s under the profiler) | `tp2-round22` | 1,128 layers in 4.08 s = 3.6 ms per layer: one GPU alone 59 % (2.1 ms; dev0 27.1, dev1 31.6), both busy 31.6 % (1.14 ms), both idle 9.8 % (0.35 ms). Host: `moe` 2.48 ms per layer, of it `res_wait` 1.84 ms (the router read-back wait that absorbs the owner-only attention + dense queue), `attention` launch 0.69, `res_launch` 0.23, `res_acquire` 0.23. Alone-time kernels unchanged from round 20d: `mx_project` 221 / 237 ms, attention ≈ 250 / 280, `stable_dot` 129 / 117, indexer 60 / 146, `expand_prepare` 21 / 23 | Step-3 budget: halving the alone time is worth up to −29 % of the step at C6 |
| Session-homed attention, step 3a: per-session homes (`DS4_HOMES=2`, alternating admission), every per-session GPU entry binds the home (`Runtime::set_home` also moves the current device), decode steps with two homes run one lane per home (home-major reordering of the items, `forward_layers_lanes` with per-lane homes), drafts per home. Lanes-only (one expert pass per lane, `DS4_HOMES_MERGE=0`) | `homes1` | C4 / C6 465 / 463 tok/s vs 574 / 544 layer-staged control — the two expert passes cost what the two-lane pipeline cost (−19 %), as expected. Outputs identical to the control for all 24 + 36 requests (decode arithmetic is placement-independent; the 25.6k prefixes come from the tier). Three placement bugs found by the gate: sampling on the lane device, a single-item forward shortcut that skipped the home binding, plus a traced window check | Scaffolding correct; the merged pass (3b) is the gain |
| Session-homed attention, step 3b: merged two-home expert pass (`DS4_HOMES_MERGE=1`): each side pulls the other's packed routes and activation (consumer pulls on its null stream, `native/homes.cu`), runs its parity's experts over all rows, and the foreign token blocks of the zero-initialised rank-slot buffers are exchanged and added (exact) | `homes1` | C4 / C6 497 / 484 tok/s vs 574 / 544 layer-staged control (−13 / −11 %), outputs identical for all 60 requests (the rank-slot design keeps decode in the production class). Profile (nsys, C6): still 60 % single-GPU time — the host issues lane A's ~100 kernels per layer, then lane B's, and each lane's GPU time ≈ its host issue time, so the two attention phases never overlap; the merged path adds a second router read-back wait and bookkeeping. Fixed on the way: cross-device event records (`invalid resource handle`), a synchronous D2D copy per side | Correct but slower; the enabler is host issue time (fusion / two host threads), see the per-layer launch census |
| Host-side budget of a production decode layer (round-22 C6 trace, CUPTI runtime records) | `tp2-round22` | Per 4.08 s window: cudaEventSynchronize (router read-back) 1,205 × = 2,090 ms; synchronous cudaMemcpy 4,077 × = 475 ms (≈30 per step: index-score read-backs in the host selection path, picks / rotary-frequency uploads, sampling reads); cudaFree 2,109 × = 437 ms and cudaMalloc 1,942 × = 117 ms (≈2 of each per layer: the transient pool is full of stale prompt-sized buffers, so decode transients are freed and re-allocated every layer; cudaFree also synchronises the device); cudaMemGetInfo 2,283 × = 76 ms; 143k kernel launches = 420 ms. Attention issue is ~100 launches per layer per GPU (dense GEMV trio `prepare`/`mx_project`/`mx_sum` ≈ 36, per-session `fast_*` ≈ 22, `transform_heads` 9) | Targets: pool reuse, pinned async uploads, GEMV-trio fusion, batched per-session attention |
| Transient pool size classes (`DS4_POOL_CLASSES=1`: capacities in 2^(1/4) steps above 16k elements, same-class idle buffers reused) | `pool1` | C4 / C6 alternating: off 566.8 / 538.0, on 568.7 / 541.0, off 568.4 / 541.8, on 569.3 / 539.6 — flat; outputs identical. The pool was already full of non-reusable sizes, so classes alone did not stop the per-layer malloc/free churn | Flat; kept (harmless) — eviction variant next |
| Transient pool: largest-first eviction of idle buffers when a drop finds the pool full (same flag) | `pool2` | C4 / C6: on 569.5 / 537.4, off 571.4 / 541.6, on 566.2 / (C6 below) — flat, outputs identical. The per-layer cudaMalloc/cudaFree churn is not on the critical path at C4/C6: the host blocks in cudaFree while the GPUs are busy anyway | Flat; kept default on (less host churn for the host-bound two-home path) |
| Pinned ring for small host-to-device uploads (`DS4_PINNED_H2D=1`: ≤256 KiB copies go host → pinned slot → `cudaMemcpyAsync`, 16 slots per device with completion events) | `pinned1` | C4 / C6: on 570.2 / 541.6, off 568.1 / 541.x — flat, outputs identical. The ~30 synchronous copies per step were not on the critical path either: at C4/C6 the GPUs are the limit during the owner-only phases (small kernels back to back), not the host | Flat; kept default on |
| Fused MXFP8 GEMV (`DS4_FUSED_GEMV=1`): FP32 input rounded to BF16 inside `mx_project`, split partials summed in the same launch by the last-arriving CTA of each tile in `mx_sum`'s order (one launch per projection instead of `prepare` + `mx_project` + `mx_sum`; the same for `stable_dot`) | `gemv1` | C4 / C6: fused 543.8 / 516.8 and 54x / 5xx (second arm) vs unfused 568.2 / 542.7 — **4–5 % slower**; outputs identical (the ordered reduction is bit-exact). The last CTA's serial sum over ~26 splits is a longer tail than the parallel `mx_sum`, and the FP32 B operand doubles the L2 reads every row-tile CTA makes. Each `mx_project` launch takes ~45 µs for a 6.5 MB weight read (5–10× off the bandwidth roofline): the kernel is latency-bound (runtime-count tile loop, no prefetch), which is the real lever | Rejected (default off, code kept); next: tune `mx_project` itself on a standalone harness |
| Standalone cold-weight GEMV benchmark on the idle inference GPU (`/tmp/gemvbench/bench2.cu`: 40 rotating weight copies, production shapes, batch 8 / 32) | GPU 1, stock clocks | Three-launch production path: wq_a 7.6 / 9.8 µs, wkv 4.4 / 5.7, wq_b half 17.0 / 23.3, wo_a half 13.2 / 18.3, wo_b half 16.5 / 22.6 µs (0.9–1.3 TB/s on the big shapes). Prefetching variants (2- and 4-deep) ±3 %; 8 splits for wq_b −10 %; a cooperative-launch fused kernel (grid sync, parallel ordered sum) 10–25 % slower and refuses grids above co-residency. Inside the serving process the same launches take 33–49 µs (p50) at a steady 2.8 GHz SM clock, 318 W, 54 % utilisation — the 2× is environmental (L2 pollution by the expert stream, concurrent copies), not the kernel | GEMV kernel work closed: ≤ 10 % of a 0.3 ms-per-layer item |
| Grouped multi-session decode attention (`DS4_GROUP_ATTN=1`): the sparse attention core runs as one launch per kernel (key gather, QK, softmax, PV) for all sessions of the step, driven by per-token descriptors (`FastTok`: session pointers + layout); each span's window update and output rotation follow the grouped launch. Replaces 4 launches × sessions per layer with 4 | `gattn1` (= `tp2-round23`) | C4 / C6 alternating, idle host: on 584.6 / 554.2, off 570.4 / 542.3, on 580.8 / 551.4 — **+1.8–2.5 %**, outputs identical for all 24 + 36 requests. Kernel test `cuda_grouped_sparse_fast_matches_per_session` (three sessions, widths 512 / 448 / 64, compressed cache) bit-identical. First attempt faulted (Xid 31): the compressed source was passed as its buffer handle instead of its device data — found by `compute-sanitizer` on the test | **Kept — deployed as round 23** |
| Grouped rotations (`DS4_GROUP_ROT=1`, with grouped attention): query rotation, window packing and output rotation run once per layer for all spans (step-concatenated rotary table) instead of three launches per span | `grot1` | C4 / C6 alternating: on 587.4 / 555.4 and 582.6 / 558.4, off 583.3 / 554.2 and 582.9 / 554.1 — C6 +0.5 %, C4 flat; outputs identical (60/60). (The first on-arm overlapped a cargo build for ~2 min.) | Kept (small gain, no regression) |
| Grouped window-ring writes (`DS4_GROUP_WIN=1`, on top of grouped rotations): one row-copy kernel from (ring slot, packed row) pairs replaces 1–2 `cudaMemcpyAsync` per span per layer | `grot2` (= `tp2-round24`) | C4 / C6 alternating: on 586.5 / 559.9 and 586.8 / 559.4, off 587.8 / 555.5 — C6 +0.7 %, C4 flat; outputs identical | **Kept — deployed with grouped rotations as round 24** (C6 555 → 560 vs round 23) |
| FP16 peer-sum collect on the full-slot prompt path (`DS4_HALF_COLLECT=1`: the peer's per-token reduced sums cross as FP16, 84 instead of 168 MB per layer) | `hcol1` | Fresh 60k / 196k, same seed, alternating: on 18.43 (outlier) / 22.63 and 7.43 / 22.13, off 7.41 / 22.00 and 7.38 / 22.00 — no gain (the collect already overlaps the owner's experts on the transfer stream) | Rejected (default off, not quality-probed) |
| **Regression found:** transient pool size classes (`DS4_POOL_CLASSES`, code default on since the round-23 image) on fresh prompts | `hcol1` image | Fresh 60k / 196k, same seed: classes off + pinned off 7.51 / 20.63 and 7.50 / 20.66; classes on 7.44 / 21.95 and 7.36 / 21.95; pinned on alone 7.49 / 20.63. Classes cost 196k **+6.4 %** (decode was flat); pinned uploads are neutral. Rounded-up prompt-sized buffers keep the cache from reclaiming pool slack | Classes default **off** in code and template (round 24 config fix) |
| Round-24 prompt profile (nsys + NVTX, 4 s of a fresh 62k prompt) | `tp2-round24` | Only layers 0–20 run all 8192 chunk rows (later layers 128 rows, ~3 ms); a full layer is 40 ms: both GPUs busy 15 ms, one GPU alone 22 ms, both idle 3 ms. Experts (S8B) take ~7 ms on both GPUs; the attention side ~17 ms. Alone time on the owner: residual path ≈ 5 ms (expand_prepare 2.1, hc sgemm `Kernel2` 1.1, finish 0.8, zero/scatter 0.6, interleave 0.2), x stage 84 MB 1.0 ms, shared expert ≈ 1.4 ms; on the peer: the 168 MB reduced-sum collect 2.6 ms, the `wo_b` input-halves exchange 1.2 ms (the two 67 MB halves crossed one after the other), its expert tail 1.0 ms. Layer-20 move of h is 671 MB (12.6 ms per chunk) | Targets below |
| Concurrent `wo_b` input-halves exchange (`DS4_HALVES_CONCURRENT=1`): each side packs its half and pushes it on its own transfer stream with per-direction events; on the null streams the second 67 MB push waited for the first | `hconc1` | Fresh 60k / 196k, same seed: on 7.36 / 19.96 and 7.33 / 19.88, off 7.55 / 20.64 and 7.47 / 20.59 — **−2 % / −3.4 %**. Same kernels, same values (exact by construction) | Kept |
| Fused finish (`DS4_FUSED_FINISH=1`): the peer's per-token sums enter `finish` directly via a per-slot code (own / peer sum / zero) instead of zero_slots + scatter_sum into the slot buffer; same values summed in the same order | `ffin1` | On top of the concurrent exchange: 7.18 / 19.58 and 7.18 / 19.52 vs 7.37 / 19.95 and 7.36 / 19.92 — **−2 %** | Kept |
| FP16 peer-sum collect, corrected (`DS4_HALF_COLLECT=1`): the earlier row patched only the device-descriptor functions; production uses `ds_moe_peer_reduce` / `ds_moe_peer_collect_reduced` (now also the fused finish) | `ffin1` | With fused finish: 6.97 / 18.75 and 7.04 / 18.82 vs 7.18 / 19.58 and 7.18 / 19.52 — **−3.7 %** more. Changes rounding of the peer sum (FP16 before the BF16 output rounding): 6.2k greedy diverges after 122 characters; quality probe GSM8K-200 98.5 %, HumanEval-164 97.6 % (= baseline) | Kept (new output class) |
| Early x staging (`DS4_EARLY_STAGE=1`): the half-precision activation crosses to the peer right after the link opens, into its own buffer, instead of after the router read-back and the shared expert | `early1` | On top of the three rows above: 6.92 / 18.66 and 6.92 / 18.59 vs 6.99 / 18.78 and 6.97 / 18.76 — −0.8 %. 6.2k greedy identical to `halfQ` (as are the concurrent exchange and fused finish together) | Kept |
| Round 25 gate: the four prompt changes together | `early1` (= `tp2-round25`) | 10/10 fresh 196k runs clean (no Xid); decode C4 / C6 583 / 556 (flat); fresh 60k / 196k 6.92 / 18.6 s vs round 24 7.50 / 20.63 (−8 % / −10 %) | **Deployed as round 25** |
| BF16 layer-20 hand-off of the residual streams (`DS4_MOVE_BF16=1`): h is BF16-exact, so it crosses as BF16 (335 instead of 671 MB per chunk) | `mv16` | Fresh 60k / 196k on round 25: on 6.90 / 18.54 and 6.91 / 18.49, off 6.92 / 18.59 and 6.88 / 18.59 — −0.4 %; 6.2k greedy identical | Kept |
| Fused query/output rotation in the prompt flash path (`DS4_FLASH_ROT=1`): the query rotation is done inside the fp32→BF16 cast before the flash kernel and the output inverse rotation + FP8 QDQ inside the BF16→fp32 cast after it, replacing two `transform_heads` passes over the 32-head tensors per GPU | `frot1` | On round 25 + BF16 move: on 6.69 / 17.79 and 6.68 / 17.79, off 6.91 / 18.47 and 6.93 / 18.49 — **−3.7 %**; 6.2k greedy identical | Kept |
| Unrounded split query projection written in place by the prompt GEMM (`DS4_Q_DIRECT`, skips the rounding copy `scatter_result`) | `qdir1` | Fresh 196k 17.98 / 17.95 vs 17.80 / 17.87 — slower, and the 6.2k greedy output changed | Rejected (reverted) |
| Round 26 gate (round 25 + BF16 move + fused rotation) | `r26` (= `tp2-round26`) | 10/10 fresh 196k clean; decode C4 / C6 585 / 560 (flat); fresh 60k / 196k ≈ 6.68 / 17.8 s (round 24: 7.50 / 20.63, −14 %) | **Deployed as round 26** |
| Two homes + merged expert pass re-run with grouped attention (`DS4_HOMES=2 DS4_HOMES_MERGE=1 DS4_GROUP_ATTN=1`), C6 only | `gattn1` | C6 494.8 tok/s vs 554 / 551 on the single path with grouped attention (control 542) — still −11 %. Outputs identical. Grouping cut each lane's attention issue from ~4 × sessions to 4 launches and moved the two-home path from 484 to 495, so issue count was part of its cost but not the whole: the second router wait, the exchange copies and the remaining ~80 per-layer launches per lane keep the lanes from overlapping | Rejected for now (default off); the two-home design stays on the shelf until the per-layer launch count is far lower |
| Owner/peer expert split by divisor (`DS4_OWNER_DIV`: the owner keeps `expert % div == 0`; hot pin, prompt and decode partitions and the device builder all follow it) — the round-20d profile showed the peer idle 20 % of the window while the owner computed | `c46-cold27` | Fresh 60k / 196k: div 2 (even/odd) 7.81 / 21.92; div 3 8.14 / 22.93; div 4 8.49 / 23.88 and 8.46 / 23.89. Monotonically worse: the peer branch (stage → experts → reduce → collect) is already the per-layer critical path, so moving experts to it lengthens the layer; the owner's extra kernels run alongside it. Per-chunk host split at div 2: total 883 ms, moe 672 (router_wait 470), attention 113 | Rejected (code kept, default 2) |
| Six-client decode profile on round 20d (nsys, 4 s during a C6 wave, 498 tok/s in that run) | `tp2-round20d` | Kernels 66 % / 67 % busy per GPU, copies 7 %, both idle 4 %; **one GPU idle while the other computes 20 % + 22 %**: per layer the owner runs attention + dense (~3.5 ms at ~30 rows) while the peer waits, then both run their experts. `project` (decode expert GEMMs) 26 % per GPU at 460 µs per launch, `mx_project` (dense GEMV) 8 %, attention ~12 %, `build_decode_descriptors` 1.4 %. P2P 15 GB per GPU per 4 s (3.4 MB average copy). The two-lane pipeline (rejected earlier: fixed costs at 30 rows) is the structural answer to the alternation; TP for the decode dense GEMVs would recover at most ~4 % | Recorded; trying speculative width first (more rows per step amortize the per-layer fixed costs) |
| Speculative width (`DS4_SPEC_K`) on round 20d, equal state (empty prefix tier, GPU base state) | `tp2-round20d` | C4 / C6: K=7 480 / 502 (repeat 474 / 505); K=10 469 / 499; K=5 459 / 503. The default 7 stays | Rejected (no gain) |
| Two-lane decode pipeline re-tested on round 20d (`DS4_DECODE_PIPELINE=1`, equal state) — the C6 profile's 42 % single-GPU idle is the owner-only attention/dense phase per layer | `tp2-round20d` | C4 396 / C6 432 vs 480 / 502 single-batch. Confirms the earlier rejection: the per-layer fixed costs of two half batches outweigh the overlap at ~30 rows per step | Rejected again |
| Prompt chunk size on round 20d (`DS4_PREFILL_CHUNK`; cold experts are re-staged every chunk, so larger chunks amortize that traffic) | `tp2-round20d` | Fresh 60k / 196k: 8192 (deployed) 7.91 / 21.97; 12288 8.22 / 23.19; 16384 8.35 / 22.76. Larger chunks lose (bigger transients, longer per-layer chain); 16384 would also eat the ~4 GiB VRAM margin at 505k | Rejected |
| Cold ring size and CTA cap on round 20d | `tp2-round20d` | Fresh 60k / 196k: control 7.91 / 21.95; `DS4_COLD_RING=512` 7.79 / 21.87 (within run-to-run noise, +3.2 GiB VRAM per GPU for the extra slots); `DS4_COLD_CTAS=128` 7.89 / 22.14 | Rejected (no clear gain; ring 512 costs VRAM margin) |
| **Two-chunk prompt pipelining** (`DS4_PIPELINE_PREFILL=1`): a prompt step carries two 8192-row chunks; per layer A's attention, A's router launched (`moe::prelaunch_router`, reused by `forward`), B's attention, then A's experts and B's experts, so the host's route wait and the peer's expert work of A overlap the owner's attention of B | `c46-cold31`–`c46-cold33` | Same-seed fresh 60k / 196k: single 7.85 / 21.86 and 7.90 / 21.92; pipelined 7.94 / 22.32, 7.93 / 22.28, with the prelaunch 7.90 / 22.28 and 7.91 / 22.29 (8,700 vs 8,855 tok/s). Host router waits halved (6.4 vs 13.2 s over the run) but the GPU time did not: the owner's stream is the critical path and its work did not shrink. Outputs: needles found, final answers identical, but the reasoning text changed; per-lane activation traces are identical for the non-paired chunks and for layers 0–2 of the first paired chunk, then lane A's layer-3 attention differs (sums −2.10e4 vs −2.24e4) — interleaving another chunk's earlier layers perturbs this chunk's later attention through state shared in the attention cache (not located) | Rejected for now (code kept, default off); the numerics question stays open |
| No-wait resident decode (`DS4_RESIDENT_NOWAIT=1`): device-built descriptors with missing experts left out, expert kernels launched before any route read-back, counts mirrored to pinned memory right after the builders, misses fixed up after the kernels (upload + a small host-descriptor group, destinations appended), device-destination collect | `c46-cold34` | Bit-identical to production on the 6.2k prompt (decode path). Equal-state C4 / C6: on 478.5 / 502.0 and 476.8 / 502.1, off 477.0 / 507.7. The per-layer host wait was not on the critical path at these batch sizes (expert weight reads and the owner/peer alternation are) | Rejected for now (code kept, default off) |
| **Device-built prompt descriptors** (`DS4_GPU_PROMPT_DESC=1`): three kernels turn the GPU router's packed routes and the layer's slot table into expert-major token-ascending rows, 128-row jobs, the cold rows for the ring path and the peer's reduce metadata (offsets/ids, destination slot, zero slots); the host reads back counts and cold rows (pinned mirrors) only | `c46-cold28`–`c46-cold30` | Byte-identical to the production class on the 6.2k prompt in all three variants. (a) cold rows read back behind the hot kernels: 8.55 / 24.21 s (60k / 196k; serialized the cold work); (b) pinned mirror + wait for counts before launching: 7.96 / 22.33 vs host path 7.82 / 22.70 — a wash (the host's ~200 ms of per-chunk descriptor work was already overlapped by the 4 slices; the GPU chain router → experts is the critical path); (c) launch the hot groups at upper bounds (rows and jobs padded with dummies) before the counts: 9.36 / 26.40 — the per-row kernels (quantize, activation, down-out) over 2× rows cost more than the wait saved. Also found and fixed: the peer's copy of the packed routes was ordered only after the link's begin event (recorded before the router kernel) — now ordered after the router | Code kept, default off; a first group at a ~50 % lower bound plus a remainder group after the counts would avoid the padding cost (estimated ≤ 2 %) |
| **Crash: Xid 31 after a 7.3k-token prompt** (production image 18c, latest builds, any config) | `tp2-round18c`, `c46-cold16/17/18` | A 7,335-token prompt (AGENTS.md summary, `warm.json`) completed its prefill and then faulted deterministically at speculative round 71 ("MMU Fault … FAULT_PDE" at the same virtual address in every process, "Out Of Range Address" warp exceptions on GPU 2). `DS4_GPU_DISPATCH_SYNC=1` localized it to `resident: peer expert kernels on device 1`; slot tables and descriptors verified clean, no eviction pressure (≤4k slots per device). Cause: `forward_resident` launches both devices' expert kernels unconditionally, but a side whose route partition is empty for a layer (all six experts of the token have the other parity) builds no descriptors, so its kernels run the persistent descriptor storage as left by the previous layer — or, right after that storage grew for a new largest batch, uninitialized memory with garbage slot pointers. Fix: skip the launch (and collect) for an empty side (`300290c`). Repro on the fix: both requests complete (`fixRepro`), no Xid. Shipped to production as `tp2-round18d-20261129` = round-18c source (`14428a2`) + this fix | **Fixed; deployed** |

## Adopting what vLLM's prefill does (2026-11-29)

The same-script comparison (report `vllm-comparison-20261129.md`) put the native engine 21% behind vLLM on a fresh 196k prompt (23.4 vs 18.6 s) and 42% behind after decode (32 s). vLLM keeps every expert in one resident TP2 layout (plus a planned host set), routes on the GPU without per-layer host syncs, and prefers 16k-token chunks.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| 16,384-token prompt chunks, retried after the free fixes (the earlier CE fault was this race) | `DS4_PREFILL_CHUNK=16384` on round 18b, fresh-process, 2 pairs | No faults, but slower: 16k 4.9 / 4.7 vs 4.3 / 4.4 s; 60k 9.4 / 9.3 vs 8.3 / 8.1 and 8.2 / 8.3 vs 7.7 / 8.7; 196k 27.0 / 26.4 vs 25.1 / 25.3 | Rejected; 8,192 stays |
| GPU router for prompt chunks (route on the GPU, read back only the compact routes) | `DS4_GPU_ROUTER=1`, fresh-process, 2 pairs | 16k 4.2 / 4.0 vs 4.3 / 3.9 s; 60k 8.0 / 7.7 and 8.0 / 8.5 vs 8.5 / 8.6 and 8.4 / 8.6 (−5%); 196k 25.5 / 24.4 vs 24.7 / 24.4 (flat). Deterministic, not bit-exact with the CPU router (rare near-ties), like decode since round 14 | **Kept**, default, round 18c (restricted to TP2 chunks: with the router also on the full-slot tail path the tails looked 10–15% slower; third cold pair 4.4 / 7.7, 8.0 / 25.1 vs 4.1 / 8.4, 7.7 / 24.7; tails on vs off 0.81–0.88 / 0.79–0.93 / 1.38–1.45 / 2.57–2.64 / 3.35–3.63 / 4.29–4.50 vs 0.69–0.71 / 0.76–0.82 / 1.20–1.45 / 2.45–2.54 / 3.32–3.44 / 4.11–4.28 — within run-order noise; C4 / C6 605 / 574, outputs identical to the CPU router on all 10 prompts; fresh-process 196k gate 5/5 clean, first-request median 37.6 s in the day's late page-cache state) |
| Full-slot prompt path for every prompt length (vLLM-style single layout for prompts after decode) | `DS4_FULL_TAIL_ROWS=524288` vs 24576, after a six-client wave, 2 pairs | 32k 9.9 / 10.0 vs 9.5 s (flat); 64k 15.3 / 15.6 vs 10.9; 128k 24.6 / 24.1 vs 18.0; 196k 36.2 / 36.0 vs 26.2 — the full path costs ~1.9 s per 8k chunk (NVMe-bound slot misses plus 16-row `project` jobs) against ~1.0 s for TP2 once its shards are warm, so TP2 wins above ~32k even in the decode-hot state; decode right after the prompt is better with the full path (505–512 vs 435 tok/s) | Rejected; 24,576 stays |

The remaining warm-server gap at 64k–196k (ft24: 10.9 / 18.0 / 26.2 s after decode vs fresh 8.3 / — / 24.3) is the first chunks' shard re-staging, which only a cheaper full-slot chunk (S8B on full slots without the intermittent fault, fewer misses) or resident shards could remove.

## Stream-ordered device frees (2026-11-29)

The vLLM comparison run on round 17 (C1/C4/C6 × 7 waves, the 28k warm-prefix decode bench, then cold 16k / 60k / 196k) faulted on the 196k prompt after ~26 s: Xid 31 "MMU Fault: ENGINE CE5" on the second Blackwell again, surfacing as `cudaMemcpy … unspecified launch failure`. Same class as round 16, a different buffer: after long decode the transient pool is full, every large prompt transient is `cudaMalloc`ed and `cudaFree`d per layer, and `cudaFree` does not wait for a peer device's copy engine that is still reading or writing the buffer under an event-ordered copy (head-parallel attention mirrors, peer staging, shard pushes all cross devices).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| All device frees via `cudaFreeAsync` on the device's null stream | round 18 (pulled after ~15 min live) | Gate and C4/C6 clean, but the vLLM comparison rerun died on the 60k prompt with `cudaMalloc(640 MB): out of memory` and device 0 at 97.2 of 97.9 GiB: `cudaFreeAsync` returns `cudaMalloc` memory to the device's default mempool, whose release threshold the slot allocator sets to the maximum, so transient bytes leaked into the pool and `cudaMalloc` could not get them back. Production reverted to round 17 | Rejected |
| Deferred frees: `ds_free` records an event on the device's null stream and `cudaFree`s the buffer once that event has completed (checked on every later free and allocation; an allocation failure waits for all pending frees and retries) | round 18b (`tp2-round18b-20261129`) | The full vLLM comparison sequence (C1/C4/C6 × 7, 28k decode bench, cold 16k / 60k / 196k / 505k, six × 404k) ran clean with VRAM flat at 93.2 GiB per GPU; fresh-process 196k gate 10/10, first-request median 36.5 (n=10, 34.3–41.4) s; C4 / C6 604 / 569 tok/s, hashes identical to round 14 | **Kept**, default, round 18b | Short reproducer (fresh, 11k, three six-client waves, cold 196k + 60k) did not trigger the fault on round 17 either (3 of 3 clean on both images); 196k cold 28.5–29.6 s vs 29.7–30.7 on round 17 (flat). Fresh-process 196k gate 10/10 clean, first-request median 36.1 (n=10, 34.1–40.9) s; C4 / C6 605 / 571 tok/s, hashes identical to round 14 | **Kept**, default, round 18 |

## Round-17 soak (2026-11-29)

Mixed workload on the live image (`tp2-round17-20261129`, shipped settings): 11k warm-up, then three rounds of two six-client waves + eight random 0.3k–8k tails + 12.6k / 16.4k / 60k prompts, then a 196k prompt and three six-client waves — 69 requests, 0 API errors, 0 Xids. The 196k prompt after the mix took 27.9 s; the six-client waves right after it ran 439 tok/s (the TP2 prompt displaced full slots with rank shards; decode reloads them over the following minute — see the shard-share experiment below).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Lower prompt-shard displacement so a solo long prompt evicts fewer full slots | `DS4_PREFILL_SHARD_SHARE=0.4` vs 0.7 (2 pairs: warm-up, two six-client waves, 196k prompt, four six-client waves) | 196k 40.5 / 37.3 s vs 30.6 / 30.7; decode waves after it 288–290 / 456–457 / 478–488 / 492–494 vs 229–240 / 437–452 / 452–477 / 453–464 tok/s. The prompt pays 7–10 s for a 5–8% faster decode recovery; the displaced slots are the cost of a fast solo prompt | Rejected; 0.7 stays |

## Benchmark trap: transient pool size in the override (2026-11-29)

The benchmark Compose override (`/tmp/c46/override.yml`) pinned `DS4_TRANSIENT_POOL_MIB` to 256 MiB while the shipped Compose, profile and model-cli template run 4,096 MiB. Every arm of today's A/Bs used the override, so the comparisons (rounds 14–17) are fair, but the absolute tail-TTFT and decode-after-prompt numbers in the rows above are pessimistic for production: with a 256 MiB pool the ~1 GB `weighted` buffer of an 8,192-row chunk is `cudaMalloc`ed and freed every layer, `capacity()` sees the dip in free VRAM and evicts experts, and the next layers upload them again. Measured on the same image (tails after a six-client wave, 2 pairs, 256 → 4,096 MiB): 1k 0.67 → 0.56–0.58 s, 2k 0.87 → 0.55–0.57, 4k 1.53 → 0.92–1.01, 8k 2.91 → 2.00–2.12, 12.7k 3.45 → 2.92–3.07, 16k 3.77 → 3.55–3.72; the six-client wave after the tails 438 → 505–510 tok/s with 16.8 → 13.0 expert uploads per decode step. The override now defaults to 4,096 MiB. Round 17 at the shipped pool size: 1k 0.54–0.56, 2k 0.56–0.58, 4k 0.93–1.08, 8k 2.04–2.20, 12.7k 2.96–3.04, 16k 3.51–3.61 s; six-client wave after the tails 502–504 tok/s, 12.7–12.8 uploads per decode step. Skipping the pool reclaim in `capacity()` for wide full-slot groups (as `DS4_RANK_RECLAIM=0` does for rank shards) was flat at this pool size (0.44–0.67 / 0.51–0.65 / 0.95–1.00 / 1.99–2.09 / 2.92–3.20 / 3.57–3.71) and was not kept. An 8,192 MiB pool vs 4,096 (2 pairs, round 17): 0.56 / 0.49 vs 0.53 / 0.54; 0.58 / 0.58 vs 0.53 / 0.52; 0.96 / 0.97 vs 0.91 / 0.91; 1.99 / 2.03 vs 1.95 / 2.04; 2.98 / 3.23 vs 3.01 / 3.04; 3.52 / 3.73 vs 3.63 / 3.53 s; post-tail wave 520 / 507 vs 507 / 488 tok/s — flat, 4,096 stays.

## Full-slot prompt path: per-device host threads (2026-11-29)

Phase timing of the full-slot tails after two six-client waves (`DS4_PREFILL_TIMING=1`, `DS4_MOE_STATS=1`): a 2,112-row chunk took 1,176 ms, 933 of it in the MoE phase with 436 full-slot uploads (5.8 GB, synchronous `cudaMemcpy` from the page cache); 4,160 rows 1,788 / 1,470 ms / 606 uploads; 8,192 rows 3,259 / 2,644 ms / 1,012 uploads. The two devices' placements ran back to back on one host thread, so each GPU idled while the other's misses uploaded.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Peer and primary placements on separate scoped threads (as the TP2 rank threads do), one `Dispatch` shared by pointer | `DS4_PROMPT_THREADS=1` | Tails after a six-client wave, off → on (2 alternating pairs): 1k 0.79 / 0.72 → 0.56 / 0.61 s; 2k 0.90 / 0.85 → 0.74 / 0.79; 4k 1.65 / 1.58 → 1.44 / 1.46; 8k 2.89 / 3.16 → 2.88 / 2.86; 12.7k 4.18 / 4.19 → 3.54 / 3.52; 16k 4.35 / 4.37 → 3.86 / 3.82; the six-client wave after the tails 441 / 460 → 467 / 474 tok/s; no faults | **Kept**, default, round 17 |

| Pinned double buffer for the full-slot uploads (eight rayon tasks fill, one `cudaMemcpyAsync`), per device | `DS4_STAGE_FULL=1` | Tails after a six-client wave, off → on (2 pairs): 1k 0.58 / 0.70 → 0.63 / 0.66 s; 2k 0.82 / 0.82 → 0.83 / 0.79; 4k 1.51 / 1.46 → 1.58 / 1.54; 8k 2.80 / 2.82 → 2.81 / 2.75; 12.7k 3.46 / 3.73 → 3.67 / 3.59; 16k 3.85 / 4.12 → 3.97 / 4.09 — flat. The 400–1,000 uploads per tail are not what bounds it | Rejected; flag kept off |
| Parallel pread warming before each full-slot upload | `DS4_FULL_PREAD=1` | off → on (2 pairs): 1k 0.62 / 0.56 → 0.76 / 0.65 s; 2k 0.82 / 0.74 → 0.84 / 0.73; 4k 1.61 / 1.53 → 1.60 / 1.52; 8k 2.86 / 2.90 → 2.75 / 2.79; 12.7k 3.47 / 3.54 → 3.69 / 3.57; 16k 4.01 / 3.90 → 4.09 / 3.92 — flat | Rejected; flag kept off |
| S8B recipe kernels for the full-slot prompt path (the pre-TP2 `DS4_RECIPE_PREFILL` switch, `recipe_group<intermediate>` on full slots) | `DS4_RECIPE_PREFILL=1` | First run faulted (Xid 31, intermittent: 1 of 2 with the device threads, 0 of 2 without, clean under `DS4_DEBUG_SYNC=1`); when it ran, tails were no faster than the 16-row `project` path: with threads 0.80 / 0.92 / 1.61 / 2.86 / 3.48 / 3.66 s vs 0.56–0.61 / 0.74–0.79 / 1.44–1.46 / 2.86–2.88 / 3.52–3.54 / 3.82–3.86; without threads 0.91–0.96 / 0.97–1.01 / 1.70 / 3.03–3.19 / 3.82–4.34 / 3.91–4.37. The kernels are not the tail's limiter; the host-to-device uploads are (NVMe-bound at ~9 GB/s: pinned staging and parallel preads were both flat) | Rejected; off (retested on round 18c after the free fixes: 3 of 3 tail runs clean, tails flat — usable as the kernel for the static-placement prompt path) |

Nsight capture of a 4,143-token tail after a six-client wave on round 17 (2.4 s window): device 0 kernels 504 ms (21%) and memcpys 995 ms (41%: 1,332 host-to-device copies, 8.0 GB at 8.7 GB/s — the full-slot uploads, 2.3x more on device 0 than on device 1, whose cache holds more of its experts); device 1 kernels 479 ms, memcpys 490 ms. The kernels are the decode `project` path with 16-row jobs (3.6–3.9k launches per device at ~63 µs: ~100 per layer), not the S8B recipe kernels, so the trellis decode is amortized over 16 rows instead of 128. Next: make the S8B path work on full slots (above), and look at why device 0 misses so many more experts.

## TP2 collect: peer-side push raced with the owner's free (2026-11-29)

Found by the new agent-turn benchmark (`/tmp/c46/tailq.sh`: fresh server, 11k warm-up, one six-client wave, then fresh prompts 1k–16k): TP2 prompts of 12.6k / 16.4k tokens right after a decode wave faulted in 4 of 5 runs on rounds 13, 14 and 15 alike (Xid 31 "MMU Fault: ENGINE CE5" on the second Blackwell, surfacing as `CUDA Engram unpack failed (719)`), while every fresh-process 196k gate and the warm-server protocol (two waves, then 15.8k / 60k / 196k) had passed. Reproducer `/tmp/c46/rep16.sh` (warm-up, one wave, 12.6k then 16.4k).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Bisect | round 13 / 14 / 15 images; `DS4_TP2_SHARD_FROM_FULL=0`; `DS4_TRANSIENT_POOL_MIB=4096` | All fault (4/5, 1/1, 1/1; 2/2; 2/3) | Not these |
| Serialize | `DS4_DEBUG_SYNC=1`; `DS4_TP2_ASYNC_PEER=0` | 2/2 and 3/3 clean | A race in the event-ordered peer copies |
| Same pull on an owner-side non-blocking copy stream (to overlap the copy with compute) | `cudaStreamNonBlocking` + events | Faulted again (reproducer 2 of 3 runs, Xid 31); `cudaFree` only synchronizes with the legacy null stream, so a transient freed by the host can still be under a non-blocking stream's copy. The null-stream placement of the pull is load-bearing, and the fresh-process cold controls showed no cost for it | Rejected |
| Collect as a pull on the owner's stream: the peer records `reduced`, the owner waits, copies `reduced → shared` with its own copy engine and records `pulled`, which the peer's next `expand_input` waits on before reusing its io region | round 16 (`ds_recipe_collect_async`) | Reproducer 5/5 clean; the destination (`shared`, an owner transient that the host may `cudaFree` once the pool is full after decode) is no longer written by the peer's engine, so a host free can no longer unmap it under a peer copy. Same data, same order: bit-exact by construction. Fresh-process 196k gate 10/10 clean, first-request median 37.7 (n=10, 36.0–44.6) s (round 14 measured 34.0 earlier in the day, but same-session fresh-process controls were equally slower by then: round 15 vs 16 cold 16k / 60k / 60k / 196k = 5.75 / 10.29 / 9.63 / 29.82 and 4.81 / 9.75 / 9.99 / 29.33 s vs 5.08 / 9.85 / 9.24 / 29.69 and 5.06 / 9.83 / 9.16 / 28.47 s — flat; the host page cache held 60% of the experts after hours of decode waves and reproducers, vs 65–75% in the morning when fresh 196k ran 23.5 s); C4 / C6 607 / 572 tok/s, hashes identical to round 14 | **Kept**, default, round 16 |

Lesson: a peer-pushed copy into another device's *transient* buffer is only safe while that buffer lives in a pool; the first time the pool is full (after a decode wave) the host frees it with `cudaFree`, which unmaps it from the peer without waiting for the peer's in-flight copy engine. Pull remote data onto the consumer's own stream, or push only into persistent buffers.

## Prompt tails on full-format expert slots (2026-11-29)

Agents mostly prefill short tails after decode (a few hundred to a few thousand new tokens on a cached prefix). Every chunk of ≥128 rows took the TP2 rank-shard path, and after decode that path re-stages ~10k shards per chunk (first chunk after a C6 wave 2.5 s: 8.3k shards cut from VRAM full slots, 2.5k staged from the host at ~0.65 ms each), so a 1k-token tail cost 1.6–2.2 s. The full-format (decode) slots already hold ~79% of the experts after decode; the pre-TP2 wide prompt path (`recipe_group<intermediate>`, S8B on full slots, expert-parallel by parity) was still in the code but unreachable and, when reached, faulted: its direct peer reads/writes (`wide_prefill`) raced (CUDA 700/719, Xid 31, masked by `DS4_DEBUG_SYNC=1`). Staging the activation and the peer's compact outputs through the existing peer copies fixed it.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| TP2 only above a row threshold (screen) | `DS4_TP2_MIN_ROWS=4096` / `8192`, direct peer access | First wide full-slot chunk (2.9k rows) faulted: illegal memory access at the residual expand, Xid 31; clean under `DS4_DEBUG_SYNC=1` (a race) | Diagnosed |
| Same with staged peer copies | + `DS4_WIDE_STAGE=1` | TTFT after a C6 wave, 1k / 2k / 4k / 8k / 12.6k / 16k tokens: `MIN_ROWS=8192` 0.79 / 0.68 / 1.13 / 3.65 / 4.25 / 7.07 s, `4096` 0.71 / 0.96 / 2.76 / 4.26 / 4.81 / 5.63, TP2 control 2.25 / 2.22 / 3.17 / 4.52 / 4.58 / — ; no faults on the full path. Global staging also moved the draft layers' wide batches to the staged path, which faulted once (719, Xid 31) in the control arm | Rule refined below |
| Threshold: three chunks instead of one (`DS4_FULL_TAIL_ROWS=24576`), same protocol, 3 arms vs 2 × 8192 and 2 × TP2-only | after a C6 wave | 8k 2.33 / 2.41 / 2.71 s vs 3.09 / 3.04 (8192) vs 3.34 / 3.17 (TP2); 12.7k 3.32 / 3.60 / 3.58 vs 4.34 / 4.30 vs 4.00 / 4.18; 16k 3.96 / 4.08 / 3.82 vs 5.48 / 5.35 vs 6.18; 1k–4k unchanged (0.45–0.69 / 0.55–0.64 / 1.02–1.15). A six-client wave right after the tails ran 509–522 tok/s with the full path vs 452–476 with TP2 or 8192 (decode after prompts is slower than steady 574 in every arm). Break-even against warm TP2 chunks is ≈ 32k tokens | **Kept**, default 24576, round 15 |
| Per-prompt rule: prompts shorter than one chunk use full slots, multi-chunk prompts keep TP2 throughout; staging for backbone layers only | `DS4_FULL_TAIL_ROWS=8192` (+ `DS4_WIDE_STAGE=1`), 2 alternating pairs | 1k 1.70 / 1.95 → 0.77 / 0.74 s; 2k 1.79 / 2.15 → 0.82 / 0.63; 4k 2.55 / 2.79 → 1.59 / 1.09; 8k 3.39 / 4.11 → 4.34 / 3.60 (TP2 in both arms; the full-path arms had cut fewer shards before); 12.6k 3.91 / 4.28 → 4.86 / 4.18; 16k 6.21 / 6.57 → 6.39 / 5.69. Stress: 30 random 0.3k–6.4k tails around C6 waves, 0 errors, 0 Xid, median TTFT 0.8 s (max 2.0 s at 6.2k); 196k afterwards 29.5 s | **Kept**, default, round 15 |

## Decode profile on round 14 (2026-11-29)

NVTX capture of a C6 wave on round 14 (4.07 s window, 3,058 MoE layers, ~19 steps/s, ~30 rows per step). Per layer the host spends 1.18 ms (MoE 0.94 of which the compact-route wait `res_wait` 0.72, `res_acquire` 0.09, `res_launch` 0.045; attention 0.24). Counting kernels and memcpys, at least one GPU is busy 92% of the MoE phase and 90% of the attention phase; the both-idle total is ~100 µs per layer (45 in the route wait, 26 in the acquire loop, 23 in attention), ~8% of the 1.33 ms layer. Per device the kernels run only 48% / 57% of the time: the two GPUs mostly work alternately (attention/dense/router on GPU 1 with head-parallel pieces on GPU 2, then the expert-parallel phase), which is the structural limit. Device time per layer: fused `project` expert kernels 357 + 403 µs (2 launches per device; ~13 experts per device per layer, ~320 GB/s effective against 1.7 TB/s, so latency- not bandwidth-bound at these row counts), `mx_project` dense 118 + 127 µs (5.5 launches per device), attention kernels (`fast_qk`/`fast_pv`/`fast_keys`/`stable_dot`/`score_packed_keys`) ~150 µs, descriptor build 25 µs per device, 83 kernels per layer in total; memcpys 11 per layer (7.4 peer) but the per-layer activation copies are cheap — the 140 µs/layer of peer-copy time is rare multi-MB transfers. Next decode levers, in order of expected value: the `project` kernel's efficiency at 1–16 rows per job (half the device time), fewer kernels per layer (attention prologue fusion / per-layer graphs), and removing the per-layer route wait (async miss flag with step replay). Host-side waits are no longer the bottleneck.

## Prompt layers: resident expert groups first (2026-11-29)

The round-13 NVTX capture showed the TP2 rank threads' `acquire` phase (host-staged shard misses, ~34 per chunk at ~2.5 ms) running with the GPUs 24% busy. Reordering each layer's expert groups so the resident shards launch first (a deep GPU queue) and the misses are staged afterwards is bit-exact (rows keep their output slots).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Hits-first expert group order in TP2 prompt layers | `DS4_TP2_HITS_FIRST=1` | Fresh-process, 5 alternating pairs, off → on: 196k 23.58 / 23.36 / 23.95 / 23.35 / 24.16 → 23.56 / 23.67 / 23.73 / 23.35 / 24.07 s (flat); 60k flat (7.4–8.3 both); 16k 2.58 / 2.40 / 2.40 / 2.93 / 2.53 → 2.73 / 3.26 / 2.75 / 2.71 / 2.94 (+0.3 s, 4 of 5 pairs). The acquire phase is not a GPU-starvation problem that a deeper queue fixes; the misses' cost sits on the device side (stream-ordered slot allocation and the upload copies on the null stream) | Rejected; flag kept off |

## Decode: GPU-resident routing and expert dispatch (2026-11-29) — [design and outcome](../docs/decode-gpu-routing.md)

C6 decode profile (round 12): GPUs 44% / 53% busy, the host blocked ~1.07 ms per layer on the router logits read-back plus ~0.28 ms of CPU top-k and descriptor work, and two-lane pipelining had shown that the per-layer host cost is the lever. Decode layers now run the router top-k, the expert grouping and the descriptor build on the GPU (`route_topk_kernel`, `build_decode_descriptors`, `ds_moe_run_resident`); the host reads back only the compact (expert, weight) pairs for LFU touches and misses and launches the fused kernels over device descriptors padded to the batch × K upper bound. The peer gets the packed routes by a peer copy and builds its own parity. Steps 1–2 (device slot table, device build verified byte for byte against the host build) preceded it.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| GPU-resident decode dispatch, A/B on round 13 (3 alternating pairs, 7 waves) | `DS4_GPU_DISPATCH=1` + `DS4_GPU_SLOT_TABLE=1` | C4 532.8 / 532.9 / 535.4 → 605.4 / 599.9 / 602.8 tok/s (+13%); C6 551.6 / 553.0 / 556.1 → 572.9 / 572.6 / 578.3 (+4%); waves within ±5; draft acceptance 0.80 on both; outputs deterministic run to run (4/4, 6/6 prompts) but not identical to the host path (0/4, 0/6: CUDA libm scores flip rare near-tie picks, accepted); fresh-process 196k gate 10/10 clean, first-request 196k median 34.0 (n=9, 32.8–37.5; run 1 after the decode A/B 52.2) s vs 34.6 (round 13, n=20) | **Kept**, default, round 14 |
| Padded zero-row jobs | before the `count == 0` early return in `project` | C6 241 tok/s (−57%): ~25 real jobs padded to 180 and every padded job still streamed the dummy expert's tiles | Fixed; part of the kept change |
| Pooled transient buffers for device descriptors | `rt.buffer` / `rt.buffer_on(peer)` | Intermittent CUDA 700 at C6 (peer null-stream kernels vs recycled pool memory on other streams); replaced by persistent per-device descriptor storage, grown rarely with both devices drained | Fixed; part of the kept change |
| Two-lane decode on top of the resident dispatch (screen) | `DS4_DECODE_PIPELINE=1` + `DS4_GPU_DISPATCH=1` | CUDA 719 (unspecified launch failure) in the first C4 wave: the lane path and the resident descriptors/peer staging are not compatible; the lane path stays a rejected reference and was not adapted | Not pursued |
| Multi-row decode steps without verification | host-path fallback (`resident skip` log) | 0 fallbacks in the C6 smoke and A/B runs: with speculative decoding every multi-row step verifies | Nothing to gain |
| Measurement trap | stale image tag in the smoke script | A diagnostic build "showed" none of its own log lines because the script still pointed at the first step-3 image; always `docker inspect` the tag's creation time against the binary | — |

## Layer pipeline: event-ordered peer copies (2026-11-29)

Nsight capture of steady 196k-prompt chunks on round 10 (4.1 s window): GPU 1 ran kernels 55% of the time, GPU 2 40%; both fully idle 20% (0.83 s in 23k gaps). Per 8k chunk the GPU compute is small (expert GEMMs ~105 ms per GPU, attention ~60 ms, dense ~55 ms) against a 1,055 ms chunk. Host structure per layer: `peer_copy` drained both GPUs (host `cudaStreamSynchronize`) for the input broadcast and again for the collect (80 drains per chunk); CPU routing 50 ms per chunk; ~100 kernel launches plus 20 descriptor copies per layer per GPU in 2,048-row groups. Between chunks: median 0 ms, with 100–200 ms pauses when the KV buffers grow by 1.5× (positions 32k/64k/128k; ~0.4 s per 196k prompt, open item: pre-size for the known prompt length).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Event-ordered broadcast/collect, round-13 A/B on round 12 (`DS4_RANK_RECLAIM=0`) | `DS4_TP2_ASYNC_PEER=1` | Warm-server 3 pairs, off → on: steady chunk 965 / 940 / 943 → 894 / 943 / 895 ms (mean −4%); collect+broadcast host time 140 → 1 ms; 196k 29.1 / 25.5 / 27.1 → 26.3 / 26.9 / 25.4 s; 16k and 60k flat. Warm-server arms vary 180–680 shard uploads per chunk, so the first-request gate series is the steadier reference: 196k 34.6 s median (n=20, 33.0–35.6) vs 35.8 / 36.7 / 36.9 off. Bit-exact | **Kept**, default, round 13 |
| Rows per S8B expert group 4,096 / 8,192 (default 2,048) | `DS4_TP2_GROUP_ROWS` | Fresh-process, two arms each: 196k 25.8 / 26.5 and 26.3 / 26.9 vs 26.8 / 25.4 s; 16k 2.42 / 3.14 and 3.84 / 3.66 vs 2.81 / 2.63 s; steady chunk 1,001–1,048 ms for all; launch time per chunk 300 → 250 → 200 ms with no chunk-time change | Rejected: launch rate is not on the critical path; 8,192 costs ~1 s at 16k |
| GPU router for prompt chunks: one warp per token computes the checkpoint's scores and top-6 with the CPU path's tie order; only the compact routes (393 KB) are read back instead of 12.6 MB of logits | `DS4_GPU_ROUTER=1` (code kept, default 0) | Routes agree with the CPU router on all but 4 of 6.9M token-layer decisions (near-ties under CUDA libm), max weight difference 2.4e-7; 16k parity hash identical, the 60k prompt's final answer identical but its reasoning hash differs (not bit-exact). Routing 50 → 6.5 ms per chunk, steady chunk 1,043 → 1,025 ms. Fresh-process pairs: 196k 26.72 / 27.05 → 26.39 / 25.75 s; 16k and 60k mixed. Warm-server pair: 196k 29.7 → 29.3, 16k 4.64 → 4.59, 60k 13.6 / 10.8 → 11.9 / 11.3 | Not adopted as default: ~3% on 196k only, and it costs reproducible hashes for every future A/B. Available for a deliberate numerics trade |
| Event-ordered broadcast and collect: pushes from the source stream with three events (`sent` after pack, `saved` after `save_owner` has read `shared`, `reduced` after the push); consumers wait on their null stream | `DS4_TP2_ASYNC_PEER=1` (code kept, default 0) | Parity hashes identical; reproducer 12/12 clean; three warm-server arms clean. Warm-server 3 pairs, off → on: steady chunk 1,088 → 1,056 ms; collect+broadcast host time 146 → 1 ms; 196k 30.2 → 28.8 s; 60k 11.4 → 10.5. **Then Xid 31 (CE5 write fault, `FAULT_PDE`, GPU 2) during a fresh-process 196k prompt** in the first group-rows sweep arm (`g2a`, 2026-11-28 23:12) | Rejected at round 11 as unsafe. **Re-gated on round 12** (no per-layer pool reclaim, the only mid-prompt `cudaFree`): fresh-process 196k 6/6, 4/4 with `DS4_DEBUG_SYNC=1`, then **20/20** clean, no Xid. The round-11 fault is attributed to `reclaim_rank_headroom` freeing a pooled buffer under an in-flight peer copy. Round-13 A/B below |

## Host page policy and shard share under shard-from-full (2026-11-29)

Warm-server arms on round 9 (`DS4_TP2_SHARD_FROM_FULL=1`). **Measurement trap:** these arms ran with `DS4_RESIDENCY_CENSUS=1`, which scans ~46M pages with `mincore` at layer 0 of every prompt chunk, ~0.5 s per chunk (~12 s over a 196k prompt, ~3.5 s over 60k). The 60k/196k figures below carry that cost; round 9's own arms did not. The clean keep-vs-cold A/B (census off) follows.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| `MADV_PAGEOUT` + `FADV_DONTNEED` of an expert's host pages when it gets a full GPU slot | `DS4_HOST_PAGE_POLICY=drop` | 16k after decode 7.4 / 7.5 s (round 9: 10.9); 60k 20.7 / 21.3, 16.8 / 18.4; 196k 45.8 / 45.9 (census on). Experts in RAM 50 GiB after the run, Engram 101–103 GiB | Rejected: harsher than `cold`, no advantage |
| `MADV_COLD` of those pages | `DS4_HOST_PAGE_POLICY=cold` | Census on: 16k after decode 5.5 / 7.1 s, 196k 41.4 / 44.7 (~12 s of census). **Census off, means of 3 pairs vs `keep`:** 11k 14.2 vs 12.3; 16k after decode **4.9 vs 12.3** (4.8 / 4.9 / 4.9 vs 11.9 / 11.7 / 13.3); 60k 12.9 vs 19.4 and 10.2 vs 14.2; 196k 28.6 vs 30.6; sequence **56.6 vs 76.5 s (−26%)**. First chunk after decode 2.5 vs 7.3 s, Engram 0.07 vs 4.1 s. Engram 102 GiB resident after each run | **Kept**, default, round 10 |
| Prompt shard share 0.3 and 0 under `cold` | `DS4_PREFILL_SHARD_SHARE=0.3` / `0` | Share 0.3: 16k 6.6, 60k 20.1 / 18.3, 196k 55.4 s; the 196k prompt streamed 84,841 shards over its 24 chunks vs 8,778 at share 0.7 (rank capacity too small, every chunk re-streams); share 0: 196k 59.4 s | Rejected: 0.7 stays |

## Cold expert reads after decode (2026-11-29)

Warm-server protocol (C6 waves, then cold 16k / 60k / 60k / 196k in the same process), round-7 image plus sampled top-k. The first 8k chunk after decode spent 21.5 s, mostly `stage_fill` (35.5 s summed): the copy threads page-faulted cold experts through the mapping in 128 KiB readahead windows, and the disk delivered ~2 GB/s. The model drive was also on a Gen4 link; it now runs Gen5 x4 (single-thread direct sequential read 10 GB/s). All arms below follow one discarded arm that re-warmed the page cache after a reboot.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| `madvise(WILLNEED)` the layer's routed experts (1) or also all of the next layer (2) before staging | `DS4_PREFETCH_EXPERTS=1/2` (code removed) | Mode 1 16k 33.8 vs controls 38.5 / 18.6 s; mode 2 196k 44.1 vs 33.8 / 35.9 s (reads layers that decoder pruning skips) | Rejected: mode 1 inside noise, mode 2 worse |
| Parallel 2 MiB `pread` of any expert not fully resident (`mincore`) before staging | `DS4_EXPERT_PREAD=1` | Means of three pairs, off → on: 11k first prompt 13.3 → 17.2 s; 16k 13.1 → 13.2; 60k 28.6 → 21.1 and 19.5 → 14.1; 196k 32.8 → 32.6. Cold sequence after decode 94.0 → 81.0 s (−14%). Copy time 46–65 s → 41–51 s. Peak disk read 3.6–5.8 GB/s either way. Repro 6/6 clean | **Kept**, live as `tp2-round8-20261129` |

| Read-ahead: while layer L runs, a dedicated 16-thread pool reads layer L+1's experts that neither GPU holds as rank shards (pruned layers excluded) | `DS4_EXPERT_READAHEAD=1` (code removed) | First arm: 16k 22.6 vs 13.3 s; disk read 808 GB in one arm (2.5× the pack): reading ahead evicts pages the current layer still needs | Rejected (stopped after one arm) |
| Dedicated 16-thread I/O pool, 8 MiB reads, one read per cold expert (the second rank skips and faults through the mapping) | code removed | Means of 3 pairs vs round 8: 11k 13.2 vs 17.0, 16k 12.1 vs 17.4, 60k **24.3 vs 15.9** (worse in all three), 16.6 vs 14.1, 196k 29.9 vs 31.1; sequence 82.9 vs 78.5 s | Rejected |
| Same, but the second rank waits for the first read | code removed | Means of 3 pairs vs round 8: 11k 17.0 vs 15.3, 16k 15.6 vs 15.0, 60k 21.9 vs 22.9, 14.8 vs 14.4, 196k 34.8 vs 32.1; sequence 87.1 vs 84.4 s | Rejected: wash |

Still open: the engine reads at 4–6 GB/s against 10+ GB/s available, but the three attempts above show the after-decode prompts are not read-bound in a way more parallel reads fix. Single warm-server arms vary 5–10 s on the same prompt (round 8's first 60k: 15.0–27.2 s across six runs), so smaller effects need more pairs. The first prompt after a restart regressed ~4 s with pread on.

## Head-parallel prompt attention (2026-11-28)

`DS4_HEAD_PARALLEL_PREFILL=1`. For prompt chunks over 128 rows of a single request, `wq_b` keeps its tensor-parallel output halves where they were computed (no q gather), so heads 32–63 attend on the peer GPU. The owner builds the FlashInfer window/compressed pages once and copies them and the selected indices into a persistent peer workspace; both GPUs launch a 32-head FlashInfer kernel. `wo_a` runs groups 0–3 on the owner (group-range GEMM on the full matrix) and 4–7 on the peer (upper rows uploaded once); `wo_b` assembles its input halves over a bf16 wire (exact: `wo_a` outputs are bf16-rounded). **Bit-exact**: fixed 60k/16k prompts with prefix tiers off give identical reasoning and content hashes to the gathered path. Raw: `results/prefill/head-parallel-20261128/`.

| Step | Result | Verdict |
|---|---|---|
| First version (mirror after local heads, fp32 `wo_b` exchange) | Exact, engaged on 20 layers per chunk, but router wait unchanged (~440 ms per 8k chunk): the fp32 halves exchange (134 MB each way, serialized) cost what the q gather saved, and the peer started its heads only after the local ones | Revised |
| Peer mirror and heads queued before the local heads; bf16 `wo_b` exchange and gather | Router wait 478.7 → 311.6 ms per chunk, chunk 1,418 → 1,128 ms; one 60k prompt 11.38 → 9.24 s | — |
| Fresh-process cold 16k / 60k ×2 / 196k | **2.76 / 8.81, 8.30 / 33.84** vs 3.17 / 10.97, 10.62 / 41.91 and 2.85 / 9.86, 9.74 / 35.37 s; 6/6 clean Xid reproducer runs | **Kept** |
| Warm-server cold | 13.6 / 27.0, 18.6 / 41.4 vs 48.1 / 21.0, 19.5 / 55.1 and 38.3 / 22.3, 12.9 / 44.8 s | Better or within spread |
| Steady C4 / C6 | 532.6 / 554.6 vs 534.0 / 554.2; hashes identical | Neutral (prompt-only change) |
| Mixed traffic | Decode 246.1 vs 260.7 / 244.2; cold TTFT 7.81 vs 7.44 / 7.31 s | TTFT +5–7%: the peer is busy with decoders' layers. Gated off when a request decodes in the same step (see next row) |
| Gate: only in scheduler steps without a decoding request | Mixed run with the gate: 0 of 8 full chunks head-parallel (identical code path to control); idle-server cold: 8 of 9 chunks head-parallel. Mixed A/B 185.3 vs 238.1 / 212.0 tok/s is run noise | **Kept** (Compose default) |

## Warm-server cold prefill (2026-11-28)

New protocol (`WARMSERVER=1`): fresh server, ~11k warm-up, **two C6 edit waves**, then cold 16k / 60k ×2 / 196k with fresh seeds. This is the production state (decode-hot cache) and is much slower than fresh-process numbers: round 5 measured 40.9 / 25.1, 18.4 / 55.4 s. Cause: after decode the cache is full of decode-hot full slots with high LFU counts; a prompt's rank shards for decode-cold experts arrive with low counts and plain LFU makes them evict each other, so every 8k chunk re-uploaded 4,400–11,400 shards (vs 150–500 on a fresh process). 16k values in this mode vary 11–41 s between controls (first prompt after decode).

| Experiment | Setting | Warm-server cold 16k / 60k ×2 / 196k | Mixed workload decode, TTFT | Verdict |
|---|---|---|---|---|
| Prompt shards may displace full slots until shards hold 70% of resident bytes, always | `DS4_PREFILL_SHARD_SHARE=0.7` (unconditional build) | 21.0 / 27.7, 20.4 / 42.5 vs 11.1 / 28.0, 23.4 / 58.3 and 28.6 / 24.7, 18.6 / 51.7 s; shard uploads per chunk 4,400–6,000 → 150–700 | 108.7 vs 169.0 / 194.7 tok/s; 12.4 vs 10.0 / 10.7 s | Rejected: decode and prompt formats thrash under interleaved traffic |
| Same, only if no decode/draft acquire in the last 3 s | `DS4_PREFILL_SHARD_QUIET_MS=3000` (code removed) | 19.1 / 26.2, 22.1 / 44.5 vs 15.1 / 28.3, 27.1 / 64.7 and 11.5 / 29.4, 22.4 / 61.8 s | 168.3 vs 218.6 / 217.6; 11.2 vs 9.8 / 10.3 s | Rejected: slow chunks exceed the window while decoders are active |
| Same, only in scheduler steps with no decoding request (explicit flag from `step_batch`) | `DS4_PREFILL_SHARD_SHARE=0.7` | **11.9** / 28.6, 19.0 / **47.7** vs 18.2 / 25.5, 19.3 / 53.4 and 26.6 / 25.3, 18.9 / 57.3 s | **238.9** vs 197.9 / 186.2 tok/s; **8.2** vs 10.6 / 11.8 s | **Kept** (profile default) |

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Event-ordered TP2 broadcast/collect peer copies instead of host syncs (both streams wait on each other's events) | `DS4_TP2_ASYNC_PEER=1` (code removed) | **Xid 31 in 1 of 6** fresh-process runs (same CE write fault) | **Rejected: unsafe.** Some buffer in the broadcast/collect path is still reused or freed under an in-flight copy; keep the host-synchronized copies |
| Prompt-shard displacement only while ≥16k prompt tokens remain | `DS4_PREFILL_SHARD_MIN_REMAINING=16384` (default) | Warm server 16k / 60k ×2 / 196k: 10.0 / 31.8, 21.8 / 46.0 s vs no minimum 49.0 / 20.7, 13.6 / 41.8 s vs share off 12.4 / 29.3, 19.5 / 52.7 and 52.5 / 25.8, 17.4 / 51.4 s. The first prompt after decode varies 11–52 s with any policy (all warm-server 16k controls: median ~15 s; without the minimum: median ~21 s over 5 runs) | **Kept** for short-prompt (agent) traffic: short prompts behave like control; long prompts keep part of the gain. Whichever prompt displaces first pays the cache conversion (re-streaming ~11k encoder shards) |
| Build missing rank shards from a resident full-format slot of the same expert (same or peer GPU) by device copy, in a pre-pass before the rank threads | `DS4_TP2_SHARD_FROM_FULL=1` (code removed) | Byte-identical (16,384+ shards verified). Warm-server cold sequence (38 full chunks): host uploads 34,622 → 29,849, 15,244 shards copied, host fill 39.3 → 29.5 s summed, **total chunk time 78.8 → 77.0 s (−2%)**. Mixed decode 205.8 / 195.7 vs 233.8, 245.4 / 239.4, 199.7 tok/s; TTFT 9.1 / 10.3 vs 7.1–9.5 s | **Rejected**: pre-built shards are often evicted again before their group runs, and keeping both formats raises memory pressure |
| Stream-ordered expert-slot allocator (`cudaMallocAsync`/`cudaFreeAsync`, pool keeps ≤256 MiB) | `DS4_SLOT_ASYNC_ALLOC=1` | Warm-server cold flat (16k 15.4 vs 15.4/37.4; 60k 28.5, 17.0 vs 27.1, 22.2 / 25.7, 16.8; 196k 42.4 vs 45.5/40.7 s). Mixed decode **246.1** vs 202.7/213.8 tok/s, TTFT **7.8** vs 9.8/11.4 s. Steady C4 541.6 vs 539.1/543.8; **C6 564.0 vs 542.4/541.4**; hashes identical; 6/6 clean Xid reproducer runs | **Kept** (Compose default). Format-changing evictions no longer synchronize the device mid-step |

### Round-7 validation (2026-11-28)

`ds4-flash-rs:tp2-round7-20261128` (round 6 + head-parallel prompt attention, gated off while requests decode), profile defaults only, bracketed by round 6: steady C4 534.4 vs 534.5, C6 554.4 vs 553.3, hashes identical; fresh-process cold 16k / 60k ×2 / 196k **3.09 / 10.04, 8.12 / 31.60** vs 7.88 / 16.08, 11.70 / 38.12 (first arm after the steady runs) and 3.21 / 9.90, 9.54 / 35.78 s; crash reproducer 6/6 clean.

### Round-6 validation (2026-11-28)

`ds4-flash-rs:tp2-round6-20261128` (round 5 + prompt-shard share with the no-decoder and ≥16k-remaining conditions + stream-ordered slot allocator), profile defaults only, bracketed by round 5: steady C4 543.3 vs 540.9/541.2, **C6 563.8 vs 539.0/542.6** (repeat on the final image: 542.7 / 562.9), output hashes identical, crash reproducer 12/12 clean. Warm-server cold 60k ×2 / 196k 21.1, 14.0 / 41.1 s vs 21.9, 17.2 / 53.6 and 34.1, 25.4 / 60.0 s (no-minimum build). Raw: `results/decode/validation-round6-*`, `results/prefill/warm-server-20261128/`.

### Round-5 validation (2026-11-28)

Clean `ds4-flash-rs:tp2-round5-20261128`, profile defaults only, bracketed by `tp2-round4-20261127` in its own configuration (peer boundary off, 12 threads). Raw: `results/decode/validation-round5-*`, `results/prefill/cold-round2-20261127/validation-*`.

| Check | Round 4 | **Round 5** | Round 4 |
|---|---|---|---|
| C4 steady | 505.2 | **535.5** | 532.8 |
| C6 steady | 525.0 | **530.7** | 525.2 |
| Output hashes | — | identical to session baseline | — |
| Cold 16k / 60k / 196k | 9.21 / 20.39, 14.60 / 44.96 s | **3.78 / 10.48, 10.17 / 38.46 s** | Xid 31 on first request (pre-existing bug) |
| Fresh-process crash reproducer | ~44% faults | **0/6** (30/30 since the fix) | — |

## Stability: Xid 31 copy-engine fault (2026-11-27)

| Step | Result |
|---|---|
| Symptom | ~44% of fresh processes faulted (Xid 31, CE write `FAULT_PDE` on GPU 2) during the first cold request; request fails with `unspecified launch failure` |
| Pre-existing? | Yes: the original image `tp2-peer-index-prefix64-20261127` faulted too |
| Not the cause | `DS4_EVICT_RANK_FIRST` (faulted with 0), `DS4_TP2_STAGE_WEIGHTS=0` (3/6), `DS4_TP2_PEER_DMA=0` (2/6), `DS4_TP2_INDEX=0` (1/5) |
| Avoided by | Prefix tiers off (0/6, changes chunk shapes), or a device sync right after the staged MoE peer collect (0/8; syncs after peer groups 3/8, primary groups 2/8, uploads 2/8 did not help) |
| Cause | The small-batch staged MoE path queues a peer→primary copy into a pooled `compact` buffer, then drops it. After a long prefill the pool is full, so the buffer is freed at once; GPU 2's copy engine then writes freed memory |
| Fix | Keep `compact` until that device's next router read (`retired_collect` in `src/moe.rs`); also complete `ds_copy_peer_f32` before returning. 24/24 clean fresh-process runs after the fix (12 with the peer boundary on) |

Diagnostic left in place: `DS4_DEBUG_SYNC=1` synchronizes both GPUs after each prefill stage and logs the stage that faulted. Bisect log: [`xid-bisect.log`](results/prefill/cold-round2-20261127/xid-bisect.log).

## Decode recovery after long prompts (2026-11-27) — [report](reports/expert-shard-eviction-20261127.md)

| Experiment | Result | Verdict |
|---|---|---|
| Decode misses evict TP2 rank shards first (`DS4_EVICT_RANK_FIRST=1`) | C6 after a 189k prompt: 179, 327, 331, 319 → 273, 525, 529, 532; mixed decode 128 → 189–191; steady unchanged | **Kept** |
| Prompt batches also evict shards first | Mixed decode 220 and best TTFT there, but isolated 189k TTFT 96 → 138 s | Rejected |
| …only once shards hold ≥ 50% of resident bytes | No TTFT cost, no reliable gain over decode-only | Rejected (simpler rule kept) |

## C4/C6 round 3 (2026-11-27) — [report](reports/c46-round3-20261127.md)

| Experiment | C4 | C6 | Verdict |
|---|---|---|---|
| Inline MoE descriptors up to 256 rows (`DS4_MOE_INLINE_WIDE=1`) | 501.1 vs 499.2/498.7 | 508.9 vs 500.5/505.3 | **Kept** |
| Pinned-ring async small H2D uploads (attention, `to_device`) | 503.9 | 506.9 (below both controls) | Rejected, code removed |
| Expert cache 88 GiB + 4 GiB VRAM reserve (`DS4_MOE_CACHE_GIB=88`, `DS4_MOE_HEADROOM_MIB=4096`) | 535.0 vs 499.0/500.5 | 533.3 vs 511.3/507.5 | **Kept** |
| Same with a 6 GiB reserve | 503.8 | 523.9 | Rejected: C4 working set needs ~78 GiB cache (cliff) |

## C4/C6 round 3: cold prefill and memory check (2026-11-27) — [report](reports/c46-round3-20261127.md)

Two warm C6 waves, then cold 189k and 473k needle prompts (fresh seeds), then C6 again. Single samples. [Raw rows](results/context/cold-after-decode-cache-88-vs-68-20261127.jsonl)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| 88 GiB cache / 4 GiB reserve vs 68 GiB / 512 MiB, long cold prompts | `DS4_MOE_CACHE_GIB=88`, `DS4_MOE_HEADROOM_MIB=4096` | TTFT 189k 102.5 vs 95.9 s, 473k 152.1 vs 149.6 s; needles found; lowest free VRAM GPU 1/2 602/2,512 vs 2,660/4,704 MiB; no allocation failures | Kept (non-reserving prefill allocations still dip 3.5 GiB below the reserve) |
| C6 decode right after the long prompts | both profiles | 141, 249, 277, 290 (68 GiB) and 127, 256 (88 GiB) tok/s vs >500 steady | Pre-existing slow recovery; fixed by `DS4_EVICT_RANK_FIRST=1` (section above) |
| Profile of a warm C6 wave (Nsight, 2.78 s) | — | Both GPUs idle 34%; 1.02 s in router `cudaEventSynchronize`; 8,498 sync `cudaMemcpy` in `ds_moe_run_dev` = 333 ms; 637–952 expert uploads = 265–335 ms; `DS4_STEP_TIMING=1`: target forward ~90% of step | Finding (motivated rows above) |

## Earlier reports, migrated

Verdicts are as stated in each report at the time. Later rounds changed the profile (for example 64-token prefill chunks were replaced by 8,192-token physical prefill with 64-token prefix checkpoints), so "kept" here means "selected by that round". Unless noted: 375 W per GPU, 225 W CPU socket, fresh process per arm, one warm-up plus six measured waves, controls listed as before/after. "Edits" is the 25,625-token Python edit with 1,500 output tokens; "404k" is six (or one) independent 404,151–404,170-token coding histories.

## Cost-aware adaptive draft budget (2026-11-27) — [report](reports/adaptive-draft-budget-2026-11-27.md)

Metric: `whole_wave_tok_s` median. Controls: `c4/c6-shared-budget-restart-control-20261127.jsonl`.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Shared draft budget maximizing expected tokens / measured draft+target step cost | `DS4_ADAPTIVE_DRAFT_BUDGET=1` | C4 460.5 vs 490.7 (−6.2%); C6 499.5 vs 495.6 (+0.8%, within noise); hashes match | Opt-in, off by default |
| First adaptive runs | curve collection also printed every confidence vector | Throughput distorted; raw files labelled `verbose-log-contaminated` | Discarded; vectors now print only with `DS4_CONFIDENCE_TRACE=1`, lookup batches excluded from cost learning |

## vLLM and Hyperflare mechanisms (2026-11-27) — [report](reports/vllm-hyperflare-followup-2026-11-27.md)

Metric: `whole_wave_tok_s` median; control C4 490.7, C6 495.6.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| CPU host-expert overlap ported to the TP2 sharded cache | CPU path on | C4 457.8 (−6.7%), C6 499.7 (+0.8%); `upstream_tok_s` 464.9 / 504.6 | Rejected; disabled |
| Hyperflare-style per-depth confidence calibration (EWMA of predicted vs observed survival) | CPU path off | C4 468.0 (−4.6%), C6 483.9 (−2.4%) | Rejected; code removed |
| CUDA graph around each routed MoE FFN group (router reads and dispatch stay eager) | `DS4_MOE_CUDA_GRAPH=1` (`DS4_MOE_CUDA_GRAPH_TRACE=1` for logs) | C4 488.8 (−0.4%), C6 498.3 (+0.5%); hashes match | Within noise; opt-in only. Full-step capture blocked by host router sync |

## Fixed shared draft budget (2026-11-27) — [report](reports/vllm-c46-decode-path-20261127.md)

Fresh-restart controls: C4 498.8, C6 504.1 tok/s.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Rank draft positions by cumulative survival across requests, fixed budget 4 tokens/request | `DS4_BATCH_DRAFT_BUDGET_PER_REQUEST` (4) | C4 481.3 (−3.5%), C6 488.6 (−3.1%) | Rejected; off by default |
| Same, 6 tokens/request | `DS4_BATCH_DRAFT_BUDGET_PER_REQUEST` (6) | C4 459.2 (−7.9%), C6 462.9 (−8.2%) | Rejected |
| Finding: local vLLM recipe | — | Full decode-only CUDA graphs, DSpark k=5, adaptive verification **not** enabled; CPU experts are its measured advantage (485 off vs 537–561 on) | Reference |

## Batch-aware confidence threshold (2026-11-27) — [report](reports/batch-adaptive-confidence.md)

Edits at C1/C4/C6, same server process across client counts. Control: threshold 0.4 for every request (C1 408.5, C4 495.0, C6 499.1).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Threshold 0.4 for one decoder, +0.1 (0.5) when several decode together | batch delta 0.1 | C1 410.0 (+0.37%), C4 497.8 (+0.56%), C6 503.8 (+0.93%); hashes match | **Kept** (default) |
| Batch delta 0.2 | — | C6 504.1 | Tied with 0.1; not selected |
| Global threshold 0.3 | — | C6 479.2 | Rejected |
| Global threshold 0.5 | — | C6 505.1 but C1 398.3 | Rejected (hurts C1) |
| Speculative width 8 (vs 7) | — | C6 496.4 | Rejected |
| Speculative width 9 | — | C6 487.0 | Rejected |

## Recommended-default headline and prefix-checkpoint fix (2026-11-27) — [report](reports/default-profile-headline-20261127.md), [report](reports/prefix-fix-benchmark-20261127.md)

Metric: `upstream_tok_s` (published convention).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Recommended TP2 defaults, prefix snapshots tied to the 8,192-token prefill chunk | image `tp2-peer-index-20261127` | C1 343.1, C4 312.0, C6 261.2 (prior release 383/584/583); first output 1.71 / 6.43 / 9.69 s | Regression: repeated prompt restored only 24,576 of 25,625 tokens |
| 64-token prefix checkpoints, 8,192-token physical prefill | image `tp2-peer-index-prefix64-20261127` | C4 491.4, C6 497.8 (+57.5%, +90.6%); first output 0.219 / 0.312 s | **Kept** |
| MoE cache 92 GiB with 64-token chunks | — | C4 533.8, C6 541.8; ~1.1 GiB free on one GPU | Rejected: unsafe for full context (later 88 GiB + 4 GiB reserve kept) |
| 92 GiB cache, TP dense projection disabled | — | Stopped at 66 MiB free after 3 waves | Inconclusive: too short and memory-bound |
| Physical prefill 16,384 tokens | `DS4_PREFILL_CHUNK=16384` | 60k TTFT 22.93 s vs 27.77 / 20.60 s (8k); 902 MiB free on GPU 2 | Rejected: headroom too small |
| Physical prefill 12,288 tokens | `DS4_PREFILL_CHUNK=12288` | CUDA launch error | Rejected |
| DSpark sidecar restore error handling | — | Intermittent CUDA `unspecified launch failure` on restore, previously swallowed as a cache miss | Fixed: request fails and engine is marked unavailable (not reproduced) |
| Reference: cold prefill on defaults | timing-only, single samples | 15.8k 19.30 s, 60k 29.17 s, 196k 63.24 s, 505k 164.40 s; six cold 404k sessions 882.0 s (median TTFT 854.1 s), min free VRAM 1,200 / 2,604 MiB | Reference |

## Wide TP2 prefill and the pack's S8B kernel (2026-11-26/27) — [report](reports/local-vllm-prefill.md)

Single cold samples after an 11k warm-up; zero prefix reuse; host page cache warm.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Reference: installed vLLM vs native 64-token chunks with deferred decoder | same rendered tokens | 16k 2.91 vs 11.78 s; 60k 8.07 vs 38.91 s; 196k 20.62 vs 159.69 s; 505k 52.92 vs 438.09 s | Reference (native 4.1–8.3× slower) |
| Pack S8B expert kernel (`xmoe_do_i8`) at 128-token chunks | `--features recipe-prefill`, control `DS4_RECIPE_PREFILL=0` | 16k 14.26 vs 21.11 / 12.85 s; 60k 50.64 vs 76.21 / 50.45 s | Inconclusive: within control spread (later used for wide TP2 prompts) |
| Two-rank EXL3 expert shards (rank-local gate/up/down) | `check_recipe_tp2.py` | Bit-exact vs vLLM extension in 4/4 cases | Correctness only |
| TP2 physical step 8,192 vs 16,384 (rank shards, sharded dense, MXFP8, BF16 index) | `DS4_PREFILL_CHUNK` | 16k 8.68 vs 12.74 s; 60k 32.12 vs 29.73 s; 68k review during generation 51.89 vs 51.91 s; longest peer stall 13.24 vs 17.94 s | 8,192 kept (one run each) |
| FP8 index + BF16 peer transfers vs BF16 index (16k step) | `DS4_PREFILL_INDEX_FP8`, `DS4_TP_DENSE_BF16_WIRE` (=0 for the BF16 arm) | 16k 4.44 vs 3.77 s; 60k 13.96 vs 14.61 s; 196k 84.84 vs 93.32 s; FP8 at 8k step: 3.77 / 13.99 / 78.86 s | FP8 on in the TP2 overlay (single samples; arms also differ by indexed LFU) |
| Repeat 8,192 vs 16,384, FP8 build | `DS4_PREFILL_CHUNK` | 16k 3.70 vs 9.64 s; 60k 11.85 vs 21.38 s; review 45.23 vs 41.50 s; peer stall 12.84 vs 14.89 s | 8,192 stays default |
| 505k prompt at 16k step, BF16 index | — | 356.32 s; 66 MiB free per card at minimum | Memory limit: no headroom at 16k step |
| Profile, 170k prompt at 98k tokens (BF16 build) | — | Radix sort 688 ms, candidate scoring 194 ms, peer copies 45.03 GB, layer-boundary residual via host 302 ms D2H | Finding (later fixed by `DS4_TP2_PEER_BOUNDARY=1`) |

## Cold prefill: deferred decoder work (2026-11-26) — [report](reports/cold-prefill-optimization.md)

64-token chunks, single samples per arm. [Data](results/upstream/cold-prefill-optimization.json)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Skip expiring hidden-state work in layers 21–39 on chunks far from a snapshot or output | `DS4_PREFILL_DECODER_PRUNE=1` | 16k 15.51 vs 18.82 / 15.64 s; 60k 43.61 vs 60.83 / 63.99 s; checkpoints byte-identical | **Kept** |
| Pass larger expert routing tables as CUDA launch parameters | — | 16k 15.04 vs 16.98 / 17.05 s; 60k 57.79 vs 59.96 / 60.58 s | Inconclusive: no verdict in report (gain 3–12%) |
| 128-token chunks | — | 16k 14.21, 13.67 s | Exploratory only |
| 512-token chunks on the direct-peer path | — | 16k 35.58 s, then Xid 31 on the second request | Rejected: copy-engine fault. Possibly the same class as the staged-collect bug fixed 2026-11-27 (see Xid 31 section), but this was the direct-peer path; not re-tested |

## Headline replay on the coding release (2026-11-26) — [report](reports/headline-reference.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Upstream edit, C1/C4/C6 (median of six second passes) | 64-token chunks, K=7 + source lookup | 382.5 / 457.5 / 502.5 vs published vLLM 282 / 518 / 557 | Reference |
| Upstream cold prefill | same | 16k 23.14 s, 60k 60.9 s, 196k 204.77 s, 505k 601.78 s (12–16× vLLM) | Reference |
| Six cold ~404k prompts (`six400.py`) | same | Stopped at 2,511 s (2,211,520 tokens processed) | Inconclusive: run interrupted |

## Concurrent output repetition (2026-11-26) — [report](reports/concurrent-repetition.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Repeated-output proposals for every client while peers decode, plus numeric extrapolation | `DS4_OUTPUT_LOOKUP=repeated` (control `single`) | C4 590.2 vs 463.7 / 462.5; C6 582.9 vs 505.2 / 505.2; first output unchanged (0.181 / 0.265 s); six-way passes 1,494 → 905; hashes match | **Kept** (concurrent-coding release) |
| Upstream headline on that release | same | C1 383, C4 584, C6 583 | Reference |

## Coding-agent follow-ups (2026-11-26) — [report](reports/agent-followups.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Cache tokenized ordinary-text spans (64 entries, 32 MiB, ≥ 512 bytes) | — | First output on changing 404k history 0.482 vs 0.847 / 0.930 s; count endpoint 1.9 vs 445.1 / 466.2 ms | **Kept** |
| Interleave two independent DSpark Markov dot products per warp | tag `checkpoint-2026-11-26-agent3-02-markov` | Pi decode 178.4 vs 178.0 / 178.4; 404k decode 256.8 vs 256.0 / 256.2 tok/s | Rejected: within noise |
| Bulk SHA-256 prefix keys (terminal digest only) | tag `checkpoint-2026-11-26-agent3-03-prefix` | First output 135.0 vs 136.6 / 139.6 ms; target lookup 0.81 vs 1.53 / 1.55 ms | Rejected: end-to-end flat |
| Selected release, six 404k sessions | — | Decode 304.5 vs 299.5 / 304.7; whole-wave 299.7 vs 282.9 / 286.4 tok/s | Reference |

## Tool-return latency (2026-11-26) — [report](reports/tool-return.md)

Real Pi edit plus tool result; first-event latency, median of two full-exchange replays.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Prefill the finished turn on idle GPUs while the tool runs (≥ 512 generated tokens, after 200 ms) | `DS4_IDLE_TOOL_PREFILL_MAX_TOKENS=32768` (0 = off) | Immediate 4.177 vs 4.165 / 4.167 s; 2 s tool 2.669 vs 4.168 / 4.223 s; 6 s tool 0.097 vs 4.166 / 4.169 s | **Kept** |
| Reuse generated KV directly instead of canonical prefill | tag `checkpoint-2026-11-26-pi-decode-kv` | 0.34 vs 4.60 / 4.28 s, but reply changed (59 vs 62 tokens, different shell call) | Rejected: output drift |
| 128-token prefill chunks | — | 3.603 vs 4.064 / 4.080 s; regenerated exchange made a different edit | Not selected (output changed) |
| Overlap Engram gathers | `DS4_OVERLAP_PREFILL_ENGRAM=1` | 4.054 vs 4.066 / 4.054 s | Flat; off |
| Router upper bound to skip experts that cannot reach the top six | tag `checkpoint-2026-11-26-pi-router-bound` | 4.079 vs 4.079 / 4.080 s | Rejected (< 3%) |

## Pi coding session (2026-11-26) — [report](reports/pi-coding.md)

One Go parser bug, three session IDs per profile, 240 s deadline.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Deployed engine vs previous engine, Pi `xhigh` | — | Clean finishes 1/3 vs 1/3 and 2/3; walls 220.3 / 240.0 / 155.0 s vs 180.0 / 240.1 / 196.8 and 240.0 / 173.6 / 97.6 s | Inconclusive: three sessions, tool output varies |
| Decode on the captured 2,786-token tool-result turn | — | 178.0 vs 178.3 / 178.7 tok/s; first event 45.4 vs 46.7 / 43.6 ms | Flat |
| Pi effort `high` instead of `xhigh` | deployed engine | 2/3 correct clean finishes (141.4, 128.5 s), third timed out | Inconclusive: supports trying `high`, needs more tasks |

## Decode round 2, single client (2026-11-26) — [report](reports/decode-round-2.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Longer repetition proposals (up to two periods, ≤ 96 tokens, ≥ 12-token suffix, three periods) | tag `checkpoint-2026-11-26-c2-01-repetition` | C1 edit 385.8 vs 366.2 / 364.8 (+5.5%); C1 404k after edits 252.9 vs 255.7 / 256.4 (−1.2%, −1.96% on repeat); fresh long-only 259.23 / 260.26 / 259.07 | **Kept** (404k ordering effect unexplained) |
| DSpark Markov shortlist (rescore top two logits per 32-token group) | tag `checkpoint-2026-11-26-c2-02-markov` | Microbench 96.6 → 28.5 µs; C1 edit 366.6 vs 383.9 / 383.5 (−4.5%); 404k 242.2 vs 253.1 / 252.4 (−4.2%); more verification rounds | Rejected |
| Vocabulary-head row tiling (two or four 8-row tiles) | tag `checkpoint-2026-11-26-c2-03-head` | C1 edit 386.8 vs 384.0 / 383.4 (+0.8%); C1 404k −0.3%; C6 edits 506.4 vs 498.8 / 500.7; C6 404k 282.7 vs 276.5 / 272.2; 48 rows 1.26 vs 2.63–2.67 ms | **Kept** |

## Single-client decode (2026-11-26) — [report](reports/single-client-decode.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Wide attention ranking (recursive top 512 per 4,096-entry tile) | tag `checkpoint-2026-11-26-c1-01-wide` | Edit 294.0 vs 293.8 / 293.8; 404k 237.1 vs 237.1 / 236.9; selector faster at 8 rows, slower at 5 rows × 404k | Rejected: no gain |
| Warp-shared expert weights (neighbour-lane word reuse) | tag `checkpoint-2026-11-26-c1-02-expert` | Edit 293.8 vs 293.9 / 293.4; 404k 237.1 vs 235.9 / 236.5; repeat 239.65 vs 239.64 / 239.31 | Rejected |
| Verified output repetition for a lone decoder (copy agreeing fields, extrapolate one decimal token) | tag `checkpoint-2026-11-26-c1-03-consensus` | Edit 366.5 vs 293.5 / 293.9 (+24.8%), repeat 365.4; 404k 256.9 vs 236.0 / 237.1 (+8.6%), repeat 256.3; C6 edits +0.4%, C6 404k −0.2% | **Kept** |

## Decode round 1, six clients (2026-11-26) — [report](reports/decode-round-1.md), [top-k](reports/attention-topk.md), [drafter inputs](reports/drafter-inputs.md), [paired index](reports/paired-index.md)

404k rows: 768 output tokens, earliest first to latest last token.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Tiled batched attention top-k (4,096-key tiles, union ranked per row) | `DS4_BATCH_TOPK=1` | C6 edits 504.4 vs 461.7 / 466.1 (+8.7%); C6 404k 333.4 vs 318.7 / 320.0 (+4.4%); C1 404k 240.2 vs 234.8; full window 286.7 vs 275.5 / 276.5; selector 180.8 → 29.7 µs | **Kept** |
| Borrow drafter logits/hidden/mixture ranges instead of copying | `DS4_DRAFT_VIEWS=1` | C6 edits 503.5 vs 504.3 / 502.9; C6 404k 328.5 vs 327.3 / 333.1 | Rejected (experiment tag) |
| Reuse dequantized index-key registers for two query rows | `DS4_PAIRED_INDEX=1` | C6 404k 335.9 vs 333.4 / 335.0 (+0.5%); reversed order 336.7 / 333.1 / 331.5; C1 241.6 vs 239.7; kernel 698.0 vs 732 µs | Rejected: gain not resolvable (edits never enter the dispatch) |
| Pack two queries into one FP32 pair (alternative layout) | microbench | 1,109.9 vs 729.6 / 732.1 µs at 202,112 × 8 | Rejected |

## Selective CPU experts at 404k (2026-11-26) — [report](reports/cpu-experts.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Up to four uncached target experts per step on a 10-thread host pool (`cepf_*`, int16 activations) | `DS4_CPU_EXPERTS=1` | Six 404k, 512 out: 266.4 vs 297.2 / 298.8; 768 out: 289.4 vs 320.9 / 324.9; 0–4 of 36 outputs identical to GPU; rel. L2 0.0009–0.0010 | Rejected; experiment branch |

## Six concurrent edits vs vLLM (2026-11-26) — [report](reports/concurrent-edits.md)

Metric: published aggregate (completion tokens / longest first-token-to-end).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| vLLM CPU experts on / off / on (same host) | `EXL3_CPU_EXPERTS` | 561.03 / 484.98 / 537.20; native 461.57 / 462.80; vLLM used 22.7 vs 3.1 cores | Reference: CPU experts give vLLM +10.8–15.7% |
| Native draft maximum 5 (vs 7) | `DS4_SPEC_K=5` | 421.2 vs 460.3 / 461.4 (−8.5 to −8.7%); 3.99 vs 4.81 accepted/round | Rejected |
| Fused gate/up expert kernel with 2 or 8 warps (vs 4) | microbench | 30 jobs 282.2 / 278.8 / 287.4 µs; 32 jobs 313.2 / 303.6 / 306.7; 8 warps 0.7% faster only at 34 jobs | Rejected: < 2% screening bar |
| Warm expert uploads on this workload | counters | 2 and 0 uploads per warm wave | Finding: little for CPU experts to take over once warm |
| Profile of a warm C6 wave (Nsight, 1.87 s) | — | Both GPUs busy 15.9%, neither 17.0%; radix sort alone 12.2% of wall | Finding (led to `DS4_BATCH_TOPK`) |

## Shared packed KV rows on prefix restore (2026-11-26) — [report](reports/shared-prefix.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Immutable views of the serialized prefix image instead of copying into new vectors | — | Six 404k, 512 out: 296.6 vs 278.2 / 278.8; 768 out: 313.2 vs 300.1 / 302.7; six 524k: 287.7 vs 202.7 / 204.4; C1 404k 234.2 vs 234.2 / 233.8; deserialization 136.61 → 0.23 ms; wall-to-ready 849 → 275 ms; anon memory 5.64 vs 8.71 / 8.57 GiB | **Kept** |

## LFU expert eviction (2026-11-26) — [report](reports/expert-cache.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| LFU with lifetime per-device counts vs LRU | `expert-cache-lfu.yml` | Six 404k, 512 out: 278.1 vs 263.8 / 258.6; 768 out: 300.0 vs 285.0 / 292.1, repeat 297.0 vs 287.1 / 285.7; C1 234.7 vs 233.8 / 233.2; uploads 2,676 → 1,191 per wave (−55.5%, −18.4 GiB) | **Kept** (opt-in at first, default from the shared-prefix round) |
| Task switch from coding to six full-window retrievals | LFU vs LRU | First wave 103.8 vs 84.2 / 109.8; next six 208.1 vs 208.5 / 213.7 | Neutral |
| Replay: segmented LRU, 25 / 50 / 75% protected | trace replay | 2,667 / 2,621.5 / 2,402 uploads per wave | Rejected (replay) |
| Replay: LFU with dynamic aging | trace replay | 1,557 uploads | Rejected (lifetime counts better) |
| Replay: farthest next use (oracle) | trace replay | 771 uploads | Lower bound |

## Expert transfers and drafter settings at 404k (2026-11-26) — [report](reports/expert-transfers.md)

Six 404k clients, 512 output tokens. Aggregate visible tok/s.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Maximum five learned proposals | — | 257.8 vs 261.4 / 260.2 (−0.9 to −1.4%) | Rejected |
| Confidence threshold 0.65 (vs 0.40) | — | 260.6 vs 260.2 / 264.2; acceptance 74% → 88%; resident 325.2 vs 317.4 / 320.9 | Rejected: delivered rate between controls, whole-wave lower |
| Profile: expert uploads during six-way decode | counters + Nsight | 2.78–2.82 GiB/s; 137 ms (9.0%) of a 1.52 s trace with neither GPU busy | Finding (led to LFU) |
| Native host run vs Docker image | — | Host-only run changed one client's output | Open: profile only in-image, output-matched |

## Long-context decode at 375 W (2026-11-25/26) — [report](reports/long-context.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Packed index scorer with 8 or 16 lanes per dot-product group | — | 404k C1 232.9 vs 212.2 / 211.8, C4 238.4 vs 221.1 / 224.4, C6 252.1 vs 231.1 / 227.8; retrieval C1 524k 371.7 vs 321.1 / 322.3, C6 524k 118.3 vs 111.1 / 111.8; kernel −17 to −45% | **Kept** |
| Host prefix RAM tier 6 GiB (vs 2 GiB) | prefix RAM budget | Six 404k: 284.6 vs 249.4 / 248.3 (+14–15%); first-response spread 1.56 vs 3.86 / 4.03 s; six full windows 214.0 vs 129.0 / 117.4 | **Kept** |
| Share the drafter's dense projections across sessions | branch `experiment/long-context-joint-draft` | C6 228.2 vs 230.9 / 231.1 | Rejected |
| Reference: client scaling at 404k, 512 out | — | C1 233.3, C4 287.6, C6 255.8 aggregate | Reference (C4 highest) |

## Published comparison and power cap (2026-11-25/26) — [report](reports/vllm-comparison.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| GPU cap 600 / 375 / 600 W, same process | power limit | Upstream edit C1 277 / 275 / 278, C4 417 / 414 / 419, C6 453 / 448 / 454 (600 W +0.9–1.2%); 524k receipts 314.4 / 314.8 / 302.6 | 375 W kept: ≤ 1.2% gain |
| Generated-output lookup under all loads (600 W) | — | C1/C4/C6 278 / 388 / 406 vs 278 / 423 / 459 | Rejected then (lone-decoder only); later superseded by `DS4_OUTPUT_LOOKUP=repeated` |
| Draft maximum 5 at C1 (600 W, function-50 edit) | — | 262.1 vs 277.7 tok/s | Rejected |
| All source lookup disabled (C1) | — | 267.9 vs 277.7 tok/s | Rejected |
| Four-tile packed projections + parallel router selection (prefill) | `DS4_PREFILL_MX_TILES=4`, `DS4_VERIFY_MX_TILES=4`, `DS4_PARALLEL_PREFILL_ROUTER=1` | ~15.8k prompts, warm cache: 1,040 → 1,176 input tok/s (+13.0%); 128-token chunks 1,319 | **Kept** (64-token chunks retained then) |
| 512-row prefill with staged expert transfers | — | Copy-engine fault twice; direct peer above 128 rows passed, 478 input tok/s | Rejected: Xid fault; production kept 64-row chunks |
| Reference: six cold independent 404k requests (64-token chunks) | 375 W | 3,714.61 s vs vLLM 187 s | Reference |

## Single-client context sweep and LiteLLM overhead (2026-11-25) — [report](reports/single-client-context.md)

128-token receipt retrieval, reasoning off, six pairs per size.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| LiteLLM proxy vs direct, OpenAI and Anthropic wire (375 W) | — | Largest route difference 0.43%; proxy adds 6–17 ms to first text | Finding: proxy overhead negligible |
| Tuned build vs control build at 600 W | 64-token chunks, `DS4_OUTPUT_LOOKUP=single`, MX tiles 4, `DS4_PARALLEL_PREFILL_ROUTER=1`, `DS4_OVERLAP_PREFILL_ENGRAM=0` | 4k 504.4 vs 357.2; 65k 447.6 vs 308.4; 524k 322.9 vs 237.8 tok/s | **Kept** (receipt workload repeats codes and benefits from output lookup) |
| Decode after a cold prompt (prefix tiers off) | `DS4_PREFIX_RAM_MIB=0 DS4_PREFIX_DISK_MIB=0` | 65k still 307.9 tok/s after ~66 s ingestion | Reference |

## Bring-up, two-card tuning and ceilings (2026-11-25) — [report](reports/workstation-history.md), [roofline](reports/roofline.md), [development history](../docs/development-history.md)

Mostly short new-code prompts (1,024 tokens) and Tetris/Go-edit screening runs, some at 600 W.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| sm_120-compatible numerics | — | 26.11 vs 25.48 tok/s | Kept for numeric compatibility (within noise) |
| Device-resident target, then GPU sampler + packed dense kernels | no drafter | 25.75 → 44.50 tok/s; 256-token Tetris to 86 tok/s | **Kept** |
| Learned drafters, released vs code-tuned DSpark | lookup off | Early 123 vs 130 tok/s; later 269.8 vs 300.6 (target-only 84.4); both match undrafted output | **Kept** code-tuned |
| Packed MXFP8 target and GPU head | K=7 | K=7 preferred for the code overlay | **Kept** |
| Split all dense projections across both GPUs (decode) | — | Slowed the short coding control | Rejected (dense TP later used for wide prompts only) |
| Direct remote expert reads | — | Slowed the short coding control | Rejected; explicit staging instead |
| Staged target expert split across cards | — | 287.97 vs 260.14 / 259.64 tok/s (768 Tetris tokens) | **Kept** |
| Learned confidence cutoff 0.4 | — | Verification rows 929 → 824, same 634 accepted; 260 → 270 tok/s | **Kept** |
| Source lookup | — | Full Go edit 470.5 tok/s, final combined profile 846.6 | **Kept** |
| Fixed 128-token source lookup on a 25,598-token rewrite | — | 211 / 1,954 proposals accepted; 166.2 tok/s vs 308.1 for the contiguous-match hybrid | Rejected; hybrid kept |
| Fixed 16-position probe / learned-only / per-request width feedback | same rewrite | 302.7 / 331.2 / 244.0 tok/s | Width feedback rejected; hybrid scheduler selected |
| Joint six-client target with sequence-local attention and drafting | — | 336 tok/s (two screening waves) | **Kept** |
| Joint attention projections and learned draft projections | — | 399 tok/s, six coding clients, bytes match serial | **Kept** |
| Packed FP32 index scorer | — | Six full windows 242.6 → 288.9 tok/s | **Kept** |
| Radix sort dispatch by row count and index width | — | 288.9 → 361.1 tok/s; 262k × 8 selection 3.71 → 2.08 ms | **Kept** |
| Reference: decode ceiling | measured VRAM 1,702 GB/s at 375 W and 600 W | 11.03 GB/token → 6.48 ms floor = 154 tok/s target-only (95.6 with BF16-expanded dense); ideal two-card split ~309 tok/s | Reference: power cap does not change bandwidth |

## Open candidates (not yet tried)

- (Done 2026-11-28, see Head-parallel prompt attention.) Cold prefill, head-parallel attention with TP-dense synergy: `wq_b` is already split by output rows (heads 32–63 computed on GPU 2) but TP dense **gathers** that half back to GPU 1 every layer (8,192 rows × 16,384 values, bf16 wire, ~0.5 GB/layer; most of the 25.9 GB TP-dense traffic). Run heads 32–63's attention on GPU 2 with an incremental KV mirror, `wo_a` groups 4–7 there, and `wo_b` split over its input: removes the q gather and halves core/rotary on GPU 1. Measured on a 60k cold chunk: TP-dense peer copies 25.9 GB / 479 ms per 3.7 s (~170 ms per 8k chunk), with GPU 1 idle during 84% of it (~145 ms per chunk on the critical path); 17.2 GB flows GPU 2 → GPU 1. Needs a 32-head FlashInfer launcher. Estimated ~14% of cold-prefill time; changes prefill numerics (q no longer bf16-wired), so the prefix key must change.
- Cold prefill, largest remaining bucket: the per-layer router wait (~480 ms per 8k chunk) is GPU attention/dense work on GPU 1 while GPU 2 idles (decoder pruning leaves layers 21–39 mostly idle). Split attention heads across both GPUs (true TP, as vLLM does), or move part of the encoder layers to GPU 2.
- Cold prefill: a pooled slot arena instead of `cudaMalloc` per new expert slot (~0.35–0.5 ms each while the cache grows); overlap or shrink the synchronous TP2 collect (~110 ms per chunk); remove the ~650 ms tail-chunk cost (first small-batch MoE step uploads full-format experts evicted by the prompt).
- Benchmark protocol: add a long-running-server cold-prefill benchmark (warm GPU cache, mixed prior traffic). Fresh-process runs make every shard upload a first use, which is why the host expert tier showed zero hits.
- Cold prefill: reduce TP dense peer traffic (25.9 GB per 3.7 s window). On a warm server, a prompt path that runs experts already resident in full (decode) format on their parity GPU, so the first prompt after decode does not re-stream ~11k encoder shards (the dominant warm-server cost).
- C6: two-microbatch pipelining across the two layer stages, or GPU-side routing to remove the per-layer router sync.
- Same-session vLLM comparison on the mixed and recovery workloads.
- C6: run each request's attention kernels as one batched launch in `forward_group` instead of serially (about 6× the launches at C6). [round 3](reports/c46-round3-20261127.md)
- Full decode-step CUDA graph replay (vLLM `FULL_DECODE_ONLY` style); needs capture-safe router and attention first. Only per-MoE-group graphs were tried. [follow-up](reports/vllm-hyperflare-followup-2026-11-27.md)
- Device-side causal-prefix draft allocator using profiled draft/target costs (the CPU-side cost-aware selector was tried). Revisit Hyperflare's allocation-surplus correction only after explaining why the local cost estimates and realized tokens per step diverge. [shared budget](reports/vllm-c46-decode-path-20261127.md), [follow-up](reports/vllm-hyperflare-followup-2026-11-27.md)
- Overlap known expert misses with independent expert computation via a bounded pinned staging buffer and a copy stream. [expert transfers](reports/expert-transfers.md)
- Overlap independent indexer and query projections before the attention launch (Flare); instrument the individual projection sites first. [concurrent edits](reports/concurrent-edits.md)
- Sweep the fused gate/up expert kernel's output tile width, keeping split-K partials and reduction order (only the 2/4/8-warp block size was tried). [expert transfers](reports/expert-transfers.md)
- Qualification not yet run on the round-3/4/5 profile: six concurrent 524k sessions, KV rotation, C1. [round 3](reports/c46-round3-20261127.md)
- Quality and soak: matched GSM8K, HumanEval, mixed-load interference and a 20-minute soak against the vLLM recipe. [vLLM comparison](reports/vllm-comparison.md)
- Pi reasoning effort `high` vs `xhigh` on a wider set of bugs and repositories. [Pi coding](reports/pi-coding.md)
