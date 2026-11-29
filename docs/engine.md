# Generation and drafters

The 40-layer target runs in two consecutive stages. Attention, hidden states, shared projections and the vocabulary head stay on the owning GPU. Target expert batches run across both cards. Decode and prompt batches of up to 128 rows use staged peer transfers. Wider prompt batches use direct peer access. Six routed experts are selected per layer. The CUDA kernels multiply the checkpoint's 3-bit EXL3 trellises and packed MXFP8 dense weights in place. The int4 Engram tables are memory-mapped on the host. Expert slots grow on demand and give back VRAM for temporary buffers and attention state.

## Native TP2 target

The target architecture shards work within each transformer layer across both RTX PRO 6000 cards. For example, each rank owns 32 of 64 attention heads and 1,152 of the 2,304 routed-expert intermediate channels. The two ranks compute the gate/up projections on their output shards and the down projection on their input shards, then reduce the partial outputs. The current release above uses two successive backbone stages. Its optional output-row split for selected dense matrices covers only part of this design.

| Serving property | Minimum or reference setting |
|---|---|
| Prefill scheduling | 8,192 input tokens per iteration across ready requests, including a single long prompt. Internal kernel tiles can be smaller. |
| Context and concurrency | 524,288 tokens per request, six concurrent sessions. The installed vLLM engine reported 2,769,546 GPU KV tokens, enough for six 404k sessions. The native workload target also includes six full resident windows (3,145,728 logical tokens) before live rotation. The vLLM pool alone covers 5.28 full windows. |
| KV and offload | FP8 KV reference, 64-token vLLM blocks, 11 GiB per rank. Compare usable token capacity and latency. Preserve live request rotation and RAM/disk prefix tiers when GPU residency is exhausted. Reference prefix budgets are 48 GiB RAM and 128 GiB disk. |
| Drafter and inputs | Released DSpark with five proposals for comparisons. Match the pack, rendered token IDs, sampling and hardware settings. Report coding-specific draft policies separately. |
| Performance | Meet or improve single-client cold first output at 16k, 60k, 196k and 505k on the same machine, and aggregate 1/4/6-client agentic coding decode. Preserve verified model output and the six-session long-context capability. |

The two-rank layout and 8,192-token scheduler are development targets. The installed vLLM image supplies the baseline. [Measured settings and cold first-output times](../benchmarks/reports/local-vllm-prefill.md)

The deployed profile uses the code-tuned DSpark drafter with up to seven proposals. It reads the three MTP shards from the pack's `drafter-code-k7` overlay and checks their tensor names, shapes and types. The released DSpark weights in the main checkpoint are also supported. A learned confidence head can shorten a draft when later positions are unlikely to match. When an edit copies text from the input, prompt lookup can propose up to 128 source tokens. The target scores the proposals, commits the matching prefix and supplies the next token. Speculative output is streamed to the client as it is verified.

| Setting | Deployed value | Purpose |
|---|---|---|
| `DS4_DRAFTER` | `code` | `released` selects the pack's original weights, `none` disables learned drafting |
| `DS4_MAX_SEQS` | 6 | Maximum GPU-resident requests, from 1 through 6 |
| `DS4_MAX_LIVE_SEQS` | 32 | Maximum admitted requests sharing the GPU slots, configurable up to 64 |
| `DS4_SWAP_QUANTUM_STEPS` | 32 | Number of prefill or decode steps a runnable request receives before it can yield a GPU slot |
| `DS4_SWAP_RAM_MIB`, `DS4_SWAP_DISK_MIB` | 49152, 131072 | On-demand host RAM and NVMe budgets for suspended live requests |
| `DS4_TIMING_RESTORES` | 0 | Set to 1 at launch to log one JSON event per completed target KV restore, including timings for each GPU and cache tier |
| `DS4_BATCH_DRAFT` | 1 | Evaluate the learned drafter for multiple ready requests together |
| `DS4_BATCH_TOPK` | 1 | Selects exact attention candidates in tiles for the qualified multirow shapes. [Benchmark](../benchmarks/reports/attention-topk.md) |
| `DS4_EXPERT_EVICTION` | lfu | Keeps frequently used experts on each card. Counts span the process lifetime. Ties use least-recent access. [Tested image and launch command](../benchmarks/reports/expert-cache.md#running-the-candidate-on-this-workstation) |
| `DS4_SPEC_K` | automatic | Defaults to 7 for code weights and 5 for released weights |
| `DS4_CONFIDENCE_THRESHOLD` | 0.4 | Use 0 to evaluate the whole learned draft |
| `DS4_CONFIDENCE_BATCH_DELTA` | 0.1 | Adds to the confidence threshold only when more than one request is decoding; this batch-aware setting is retained by default |
| `DS4_ADAPTIVE_DRAFT_BUDGET` | 0 | Experimental shared draft-token budget from confidence and observed draft/target costs. Mixed C4/C6 results; leave off by default. Uses the normal confidence threshold until enough samples exist. [Results](../benchmarks/reports/adaptive-draft-budget-2026-11-27.md) |
| `DS4_ADAPTIVE_DRAFT_BUDGET_TRACE` | 0 | Log selected budgets and sampled cost points periodically |
| `DS4_CONFIDENCE_TRACE` | unset | Print per-request confidence vectors and accepted draft counts; diagnostic only, adds log output |
| `DS4_MOE_CUDA_GRAPH` | 0 | Experimental replay of routed MoE FFN groups only. Did not show a reliable C4/C6 gain; it does not capture a full decode step. [Results](../benchmarks/reports/vllm-hyperflare-followup-2026-11-27.md#cuda-graph-replay-experiment-2026-11-27) |
| `DS4_MOE_CUDA_GRAPH_TRACE` | 0 | Log MoE graph capture and replay events |
| `DS4_MOE_CACHE_GIB` | 88 in the recommended TP2 profile | Upper limit for routed expert slots per GPU. The cache also stops growing at the free-VRAM reserve below and gives slots back when KV or pooled buffers need memory. [Results](../benchmarks/reports/c46-round3-20261127.md) |
| `DS4_MOE_HEADROOM_MIB` | 4096 in the recommended TP2 profile (512 if unset) | Free VRAM kept outside the expert cache for allocations that cannot reclaim slots. 6144 lost most of the C4 gain |
| `DS4_EVICT_RANK_FIRST` | 1 | Decode and draft misses evict TP2 prompt rank shards before full expert slots, so decode recovers right after long prompts. Set 0 for plain LFU order. [Results](../benchmarks/reports/expert-shard-eviction-20261127.md) |
| `DS4_MOE_INLINE_WIDE` | 1 | Pass routed groups of up to 256 rows to the GPU as kernel parameters instead of synchronous copies. Set 0 to restore the copies above 64 rows |
| `DS4_HEAD_PARALLEL_PREFILL` | 1 in Compose (0 if unset) | Split prompt attention heads across both GPUs for single-request chunks over 128 rows when no request is decoding: the peer attends heads 32–63 from mirrored pages, `wo_a` and `wo_b` are split to match. Bit-exact with the gathered path. Needs `DS4_TP_DENSE=1`, `DS4_PREFILL_LT=1` and FlashInfer prefill. [Ledger](../benchmarks/experiment-ledger.md) |
| `DS4_PREFILL_SHARD_SHARE` | 0.7 in Compose (0 if unset) | In scheduler steps without a decoding request, prompt rank shards may displace full (decode) expert slots until shards hold this share of resident bytes. Fixes shards evicting each other on a warm server. [Ledger](../benchmarks/experiment-ledger.md) |
| `DS4_PREFILL_SHARD_MIN_REMAINING` | 16384 | Only prompts with at least this many tokens left displace decode slots; short prompts keep the decode experts their tail and first decode step need |
| `DS4_SLOT_ASYNC_ALLOC` | 1 in Compose (0 if unset) | Allocate and free expert slots with the stream-ordered allocator, so format-changing evictions do not synchronize the device. Steady C6 542 → 564 |
| `DS4_TP2_PEER_BOUNDARY` | 1 in the recommended TP2 profile | Copy the layer-20 residual and mixing state GPU-to-GPU during prompt ingestion instead of through host memory (5 GB/s). The copy completes before the source can be freed |
| `DS4_RECIPE_ASYNC_META` | 1 | Upload TP2 prompt-expert group descriptors through pinned buffers instead of synchronous copies |
| `DS4_TP2_PARALLEL_STAGE` | 1 | Fill prompt rank-shard staging buffers from the rayon pool |
| `RAYON_NUM_THREADS` | 24 in Compose | CPU pool for prompt routing and Engram gathers |
| `DS4_PREFILL_SAMPLED_TOPK` | 1 in Compose (0 if unset) | Exact sampled-threshold top-512 selection for prompt index rows instead of a full segmented radix sort. Bit-exact; 196k cold prompts 12–20% faster. [Results](../benchmarks/reports/round8-20261129.md) |
| `DS4_EXPERT_PREAD` | 1 in Compose (0 if unset) | Before staging a prompt rank shard, read any of the expert's pages that are not in the page cache with parallel 2 MiB `pread`s instead of mapping faults. After decode: cold prompt sequence 14% faster; first prompt after a restart ~4 s slower. [Results](../benchmarks/reports/round8-20261129.md) |
| `DS4_TP2_SHARD_FROM_FULL` | 1 in Compose (0 if unset) | Build prompt rank shards from full expert slots already resident on either GPU (device copies locally, one peer push remotely) instead of staging them from host RAM. Bit-exact. The first prompt chunk after a decode run drops from ~13 to ~6 s. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_HOST_PAGE_POLICY` | `cold` in Compose (`keep` if unset) | With shard-from-full, what happens to an expert's host pages once a GPU holds it as a full slot. `cold` marks them first to reclaim (`MADV_COLD`), so decode runs evict those copies instead of the Engram tables; the first prompt after decode drops from ~12 to ~5 s at 16k and the cold prompt sequence after decode by 26%. `keep` leaves them to the kernel; `drop` (`MADV_PAGEOUT` + `FADV_DONTNEED`) was no better than `cold`. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_TP2_ASYNC_PEER` | 1 in Compose (0 if unset) | Event-ordered direct-peer broadcast and collect for TP2 prompt layers: copies are pushed from the stream that owns the source and consumers wait on events, so the host no longer drains both GPUs twice per layer. Bit-exact; steady 8k chunk −4%, first-request 196k −5%. Since round 18 every device free is stream-ordered (`cudaFreeAsync` on the device's null stream), so a transient freed by the host after the pool filled up can no longer be unmapped under a peer copy engine (Xid 31 CE faults on long prompts after decode). The collect is a pull on the owner's stream since round 16 (the peer-side push raced with the owner freeing the destination after decode had filled the transient pool; Xid 31 on the peer's copy engine, 4 of 5 reproducer runs → 5 of 5 clean). Requires `DS4_RANK_RECLAIM=0`: with the per-layer pool reclaim a pooled buffer was freed under an in-flight peer copy (Xid 31). Gate: 30/30 fresh-process 196k runs. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_TP2_GROUP_ROWS` | 2048 | Routed rows per S8B expert group in TP2 prompt layers. Larger groups mean fewer kernel launches per layer and more scratch per GPU |
| `DS4_GPU_ROUTER` | 0 | Score and select experts for prompt chunks on the GPU and read back only the compact routes. Agrees with the CPU router except for rare near-ties (CUDA libm rounding), so outputs are not bit-exact with it off; ~3% faster at 196k. `DS4_ROUTER_VERIFY=1` logs the differences. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_GPU_SLOT_TABLE` | 1 in Compose (0 if unset) | Device mirror of the full-slot pointer table (one u64 per layer × expert), updated with every full-slot insert and eviction. Required by `DS4_GPU_DISPATCH`. `DS4_SLOT_TABLE_VERIFY=1` compares it with the host map after every step (diagnostic) |
| `DS4_GPU_DISPATCH` | 1 in Compose (0 if unset) | Decode layers route (top-k), group and build their expert descriptors on the GPU (`route_topk_kernel`, `build_decode_descriptors`); the host reads back only the compact (expert, weight) pairs for LFU touches and misses, then launches the fused expert kernels over device descriptors padded to the batch × K upper bound. C4 +13%, C6 +4% (round 14). Outputs are deterministic run to run but not bit-identical to the host path: the GPU scores use CUDA libm, which flips rare near-tie expert picks (draft acceptance unchanged at 0.80). `DS4_GPU_DISPATCH_VERIFY=1` compares device-built descriptors with the host build; `DS4_GPU_DISPATCH_SYNC=1` synchronizes after each stage and names the faulting one (diagnostic, slow). [Results](../benchmarks/experiment-ledger.md) |
| `DS4_FULL_TAIL_ROWS` | 24576 in Compose (8192 if unset) | Prompts with fewer new tokens than this run their expert layers on the full-format (decode) slots, expert-parallel across both GPUs with the S8B kernels, instead of the TP2 rank shards. Short tails after decode no longer re-stage thousands of shards: 1k / 2k / 4k tails after a C6 wave 1.7–2.2 / 1.8–2.2 / 2.6–2.8 s → 0.74–0.77 / 0.63–0.82 / 1.1–1.6 s (round 15). Three chunks measured best after decode: 8k / 12.7k / 16k prompts 3.2–3.3 / 4.0–4.2 / 6.2 s (TP2) → 2.3–2.7 / 3.3–3.6 / 3.8–4.1 s; longer prompts keep TP2 for every chunk (break-even ≈ 32k). 0 disables. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_WIDE_STAGE` | 1 | Backbone prompt batches wider than 128 rows on the full-slot path stage the activation and the peer's compact outputs through explicit peer copies; the legacy direct peer reads/writes faulted (CUDA 700/719, Xid 31) on 2.9k-row tails. Draft layers keep the direct path |
| `DS4_PROMPT_THREADS` | 1 | Full-slot prompt batches (≥128 rows) run the two devices' expert placements — slot acquires with their synchronous host uploads, descriptor builds and kernel launches — on separate host threads, so the two GPUs' upload streams overlap instead of alternating. Tails after a six-client wave: 1k 0.72–0.79 → 0.56–0.61 s, 2k 0.85–0.90 → 0.74–0.79, 4k 1.58–1.65 → 1.44–1.46, 12.7k 4.18 → 3.53, 16k 4.36 → 3.84 (round 17). 0 runs them sequentially |
| `DS4_FULL_PREAD` | 0 | Parallel 2 MiB preads of an expert's non-resident pages before its full-slot upload in wide prompt groups. Flat on tails after decode (2 pairs), so off |
| `DS4_STAGE_FULL` | 0 | Full-slot uploads of wide prompt batches through a pinned double buffer (eight-thread fill, one async DMA) instead of a pageable `cudaMemcpy` per expert. Flat on tails after decode (2 pairs), so off. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_TP2_MIN_ROWS` | 128 | Minimum rows for a backbone prompt chunk to take the TP2 rank-shard path (smaller chunks use full slots) |
| `DS4_TP2_HITS_FIRST` | 0 | Order each TP2 prompt layer's expert groups so resident shards run before the misses are staged. Bit-exact; fresh-process 196k flat and 16k +0.3 s over 5 pairs, so off. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_NVTX` | 0 | Emit NVTX ranges for the prompt phases so Nsight can attribute GPU busy time per host phase (`-t cuda,osrt,nvtx`) |
| `DS4_RANK_RECLAIM` | 0 | Whether the prompt rank-shard capacity check may reclaim pooled transient buffers. Off by default: with the expert cache at its headroom the reclaim fired every layer and synchronized the GPU (~234 ms per 8k chunk); shortfalls evict a shard instead. 196k cold prompts −2.8 s. [Results](../benchmarks/experiment-ledger.md) |
| `DS4_DECODE_PIPELINE` | 0 | Run decode batches of 2+ sessions as two interleaved lanes. Bit-exact but slower (C6 480 vs 556 tok/s): per-layer fixed costs double. Kept for reference; see docs/decode-pipelining.md |
| `DS4_SHARD_VERIFY` | 0 | Compare the first N GPU-built shards byte for byte with host-built ones and log mismatches; diagnostic only, slow |
| `DS4_RESIDENCY_CENSUS` | 0 | At layer 0 of each prompt chunk, log how much of the routed-expert checkpoint is in the page cache, split by GPU residency; diagnostic only |
| `DS4_ENGRAM_MLOCK` | 0 | Lock the 103 GiB Engram tables in RAM (needs `ulimits: memlock: -1`). Helps prompts after decode, costs 1–2 s on a fresh server and 103 GiB of RAM; not recommended. [Results](../benchmarks/reports/round8-20261129.md) |
| `DS4_PREFILL_TIMING` | 0 | Set 1 to log a host time split of each prompt chunk (attention, router wait, routing, TP2 expert phases, uploads, expert preads, Engram) |
| `DS4_DEBUG_SYNC` | 0 | Set 1 to synchronize both GPUs after each prompt stage and name the stage whose queued work faulted. Very slow; diagnostic only |
| `DS4_MOE_STATS` | 0 | Set 1 to log expert routes, uploads and the full-slot/rank-shard census once per target, verification and draft pass |
| `DS4_STEP_TIMING` | 0 | Set 1 to log the host time split (draft, target forward, scoring) averaged over 256 concurrent decode steps; diagnostic only |
| `DS4_PROMPT_LOOKUP`, `DS4_LOOKUP_K` | 1, 128 | Copy proposals from source tokens already present in the prompt |
| `DS4_OUTPUT_LOOKUP` | `repeated` in the recommended TP2 profile | Use recent verified output for a single client and repeated patterns from each active client's own output concurrently. Weak concurrent matches fall back to DSpark. Select `single`, `0` or `1` to change the policy. |
| `DS4_C1_OUTPUT_CONSENSUS` | 1 in the recommended TP2 profile | Use repeated output structure for a lone decoder. Set to 0 to disable single-client consensus. |
| `DS4_EXTEND_REPETITION` | 1 in the recommended TP2 profile | Extend strongly supported repetition proposals to two periods and up to 96 tokens for single-client and concurrent decoding. |
| `DS4_HEAD_ROW_TILES` | 1 in the recommended TP2 profile | Reuse vocabulary-head weights across multiple eight-row tiles during target verification. |
| `DS4_TP2_INDEX` | 1 in the recommended TP2 profile | Split eligible prompt-index query tiles across both GPUs. The isolated index stage is faster; request-level impact depends on workload. Set to 0 to disable. |
| `serve --chunk-size` | 8192 in the recommended TP2 profile | Physical prompt compute batch size. Prefix KV checkpoints are 64-token aligned and independent of this size. The engine stores sparse geometric checkpoints plus the final reusable block to bound snapshot memory on long prompts; changing prefill batching no longer changes warm-prefix alignment. |
| `DS4_RECIPE_PREFILL` | 0 | Use the model pack’s S8B expert kernel for target prefill batches of at least 128 tokens. Requires the `recipe-prefill` Cargo feature. [Build and comparison](../benchmarks/reports/local-vllm-prefill.md) |
| `DS4_PREFILL_DECODER_PRUNE` | 0 | Set to 1 to defer the 19 local decoder layers on prompt chunks whose state will expire before the next reusable prefix or output. [Cold-prefill measurements](../benchmarks/reports/cold-prefill-optimization.md) |
| `DS4_PREFILL_MX_TILES`, `DS4_VERIFY_MX_TILES` | 4, 4 | Number of packed projection tiles per block during prompt ingestion and multi-token target verification |
| `DS4_PARALLEL_PREFILL_ROUTER` | 1 | Select routed experts across prompt rows using the CPU worker pool |
| `DS4_OVERLAP_PREFILL_ENGRAM` | 0 | Optionally overlap Engram reads with target GPU work during prefill |
| `DS4_ADAPTIVE_LOOKUP` | 1 | Select learned vs. source proposals from contiguous matches. Use 0 for fixed-width source lookup |
| `DS4_PREFIX_RAM_MIB`, `DS4_PREFIX_DISK_MIB` | 6144, 65536 | Compose prefix budgets in MiB. A standalone process defaults to 2048 MiB RAM. |
| `DS4_AGENT_TEXT_CACHE` | 1 | Reuse token IDs for unchanged text in later requests. [Long-history replay](../benchmarks/reports/agent-followups.md) |
| `DS4_IDLE_TOOL_PREFILL_MAX_TOKENS` | 32768 | Maximum tool-call history length eligible for prefill while the engine is idle. [Tool-return benchmark](../benchmarks/reports/tool-return.md) |
| `DS4_HOST_PREFIX_DIR` | `~/.cache/ds4-flash-rs/prefix` | Private host bind mount for restart-persistent KV and drafter windows |

From the repository root on the workstation, select the released drafter with the following command. Omit the environment overrides to return to the deployed profile.

```sh
DS4_DRAFTER=released docker compose --env-file ../models/.env -f compose.yml -f deploy/profiles/decode-round2.yml -f deploy/profiles/coding.yml -f deploy/profiles/concurrent-coding.yml up --no-build -d --wait
```

For a target-only control, set both `DS4_DRAFTER=none` and `DS4_PROMPT_LOOKUP=0`. Standalone commands also accept `--drafter code|released|none` and `--spec-k N`. Compose sets the numerical and hardware switches used in the benchmarks. [Deployment configuration](../compose.yml)
