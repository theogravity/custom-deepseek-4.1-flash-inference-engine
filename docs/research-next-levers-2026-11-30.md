# Research: what else to try (2026-11-30)

Context: round 20d at GPU base state is 1.5x behind vLLM on fresh long prompts (21.9 vs 14.9 s at
196k), 12 % behind at six-client decode (481 vs 547), ahead on short agent turns and at one and
four clients. Every scheduling lever has been measured (device-built descriptors, slicing, owner
divisor, chunk size, cold ring, two-chunk pipelining, two-lane decode) — none moved the GPU time.
What follows is what the literature and the other serving stacks do that this engine does not,
with the engine's own profile numbers (round 20d, nsys) attached.

Kernel-family shares of a 4 s window:

| | prompt (fresh 196k, mid-prompt) GPU 1 / GPU 2 | six-client decode GPU 1 / GPU 2 |
|---|---|---|
| experts (S8B / `project`, incl. decode dense GEMVs) | 15.8 / 16.2 % | 36.6 / 37.4 % |
| **indexer** (lightning-indexer scoring, top-k, key gathers) | **10.5 / 11.4 %** | **6.8 / 8.5 %** |
| attention proper (sparse MLA) | 7.4 / 7.4 % | 5.6 / 5.9 % |
| dense (TP GEMMs, quantize, residual expand) | 11.9 / 7.3 % | ~1 % |
| kernel launches per layer per GPU | ~45 | ~17 |

## 1. The indexer is the long-context tax — and it is tunable without new kernels

The lightning indexer scores every query against the whole causal prefix in each of the 21 full
layers. In our profile it already costs 1.5x the attention it feeds at ~100k context, and it grows
linearly with position; in decode it is 7–8.5 % of GPU time. The literature says the same:
ADIndex finds the indexer "can account for more than 50 % of total prefill GPU time at long
context"; the Multi-layer Indexer (MLI) paper finds the indexer scan, not the attention, is where
long-context decode time goes.

- **MLI (no training, no new weights):** adjacent layers select nearly the same tokens, so a layer
  can reuse the previous indexer layer's selection; the remaining indexers then overlap their
  layer's attention. Decode +7.9–14.5 % at 128K on V3.2, accuracy within a few points on
  LongBench/RULER. For us: reuse `state.selected` from layer l−1 on alternate layers (a flag), run
  the kept indexers concurrently. Prompt gain at 196k likely 5–10 %, decode 3–5 %. **Lossy**: gate
  on needles, GSM8K-200, HumanEval-164 and the class comparisons; off by default if quality moves.
- **IndexCache** (drop indexers on some layers, keep a fraction) — same family, same gate.
- **ADIndex** needs distillation training — not for us.
- vLLM's work on the same problem: a faster `topKperRow` decode kernel plus a long-context variant,
  a per-row algorithm choice that fits one CUDA graph (+17 % per-token at 128K decode), and an
  "indexer overlap via multistream" item still open. Our top-k already runs on the GPU
  (`DS4_GPU_INDEX=1`); the multistream overlap of indexer and attention is the lossless version of
  MLI's second half and worth trying first.

**Checked in the code (01:30):** this model already shares the indexer across layers. `select()`
runs only on a group's owner layer and on layers 24/28/32/36 (`if layer == owner ||
[24, 28, 32, 36].contains(&layer)`); the other layers reuse the owner's picks. So the MLI
"reuse adjacent layers" idea is built into V4.1 Flash's architecture, and the 10–11 % indexer
share in the profile is already the shared cost. Cross-group reuse would be a different, larger
approximation; not pursued. The lossless multistream overlap is limited to overlapping the index
scoring with the same layer's q/kv projections (small). Item 1 is therefore mostly closed; the
indexer's cost is compute on tensor cores (fp8 MMA mode on) and only algorithmic changes with
training (ADIndex) would reduce it.

Quality baseline for any lossy change, round 20d, `quality_probe_sandboxed.py` (greedy, thinking
off): GSM8K-200 197/200 = 98.5 %, HumanEval-164 160/164 = 97.6 % (recipe reference 98.5 / 96.3).

## 2. Decode: launch count and host syncs, i.e. CUDA graphs and fusion

vLLM's May-2026 leaderboard post: fusing the small per-layer kernels (norms, RoPE, indexer norm,
FP8 quantization, KV writes) took them from ~33 kernels per layer toward ~10 and gave 1.28x at
batch 1; DeepSeek's own serving runs 11 kernels per decode layer. We launch ~17 per layer per GPU
in decode and the C6 profile shows 28 % idle on each GPU, much of it inter-kernel gaps.

- **Full decode-step CUDA graphs (vLLM `FULL_DECODE_ONLY`, SGLang verify graphs per verification
  length):** the structural cure for launch gaps. Blockers here: the per-layer host read-back of
  routes (`forward_resident` still waits to `acquire`), cold-expert misses (host upload), the
  drafter's variable verification length. The MoE-Prism approach fits us: cut every layer at the
  attention/MoE boundary, capture the routing-insensitive attention+dense+router segment per batch
  bucket, keep the MoE eager. The ledger's open item "full decode-step CUDA graph" becomes
  "attention-segment graphs first". Expected: a good part of the 28 % idle at C1–C4.
- **Kernel fusion** for the small decode kernels (`prepare`, `mx_sum`, `normalize_rows`, `expand`,
  quantize): same target, no graph machinery; ~2–3 % per fused pair.
- **Deferred miss check** for the resident path: launch the device-built decode descriptors and the
  expert kernels without waiting for routes, read `counts[2]` (missing) at the layer end; with the
  pinned hot set, ~1.7 misses per step today. Removes the per-layer D2H bubble.

**Measured (02:00):** the deferred miss check (`DS4_RESIDENT_NOWAIT`) is implemented, bit-identical,
and flat at C4/C6 (478 / 502 vs 477 / 508). The host wait was not the bottleneck; the remaining
decode floor is expert weight reads (~150 distinct experts × 12.7 MB per layer per six-client step
≈ 22 ms of the ~40 ms step across both GPUs) plus the owner/peer alternation. Graphs and fusion
would only trim the ~4 % both-idle share. That makes speculation (tokens per weight read) the one
decode lever left.

## 3. Speculation: chains are leaving tokens on the table

Our DSpark drafter accepts ~3.4 tokens per round at K=7; K=5 and K=10 were no better. The C2T
paper measured an MTP-style head on MT-Bench at τ=2.12 with chain drafting versus 3.86 with
EAGLE-2-style dynamic trees; DeepSeek reports ≥80 % per-position acceptance for MTP-1. Tree
verification multiplies accepted tokens per step while the extra verify rows are nearly free for a
weight-bandwidth-bound expert pass (more rows, same distinct experts). vLLM/SGLang trees exist for
EAGLE; for an MTP/DSpark drafter it needs tree attention masks in verification and a branch
allocator (our "device-side causal-prefix draft allocator" item). Expected: +30–50 % tokens per
step at one to four clients, less at six. The largest decode lever on the list; multi-day.

**Design written (`tree-speculation-design.md`, 02:10):** trees pay at one to three sessions (the
step is latency-bound there) and are a wash at six (weight-bandwidth-bound; more rows touch more
experts). Behind a session-count schedule. Three to five days; not started.

## 4. PCIe traffic on prompts: one-shot push instead of stage+collect

20 % of each GPU's prompt window is copy-only time: half-precision x staging (84 MB), the reduced
output back (168 MB fp32) and 13 GB per 4 s of cold-expert staging. vLLM TP2 on PCIe uses its
custom one-shot all-reduce for small messages and NCCL above a threshold; community kernels for
RTX PRO 6000 PCIe boards report ~7 % decode gains and "remote stores are faster than remote loads".
For us: let the peer *push* its per-token sums straight into the owner's buffer (one P2P store
kernel, no collect copy), and quantize the staged activation to FP8 with the S8B scales the recipe
already computes (half of 84 MB). The earlier direct-peer-write path faulted (round 15) because
its ordering was wrong, not because the idea is; the transfer-stream pattern from round 20d is the
template.

## 5. Cold experts on the CPU for the handful of rows they get

Cold experts receive ~0.5 % of prompt routings: about five rows each per chunk, yet each costs a
12.7 MB PCIe transfer and a side-stream GEMM. Fiddler/Apex/AdaOffload all pick CPU execution for
low-token-load experts because the transfer costs more than the compute; the recipe ships a CPU
EXL3 trellis runtime (`cpuexp`, 251 GB/s on this host). 2,471 cold layer-experts per chunk × 12.7 MB
= 31 GB of host reads ≈ 155 ms per chunk on the CPU, against ~135 ms of PCIe per GPU today — a
wash on time but it frees the PCIe links (item 4) and the GPU side streams. Worth a prototype only
after item 4 shows PCIe is still the limiter.

## 6. Things checked and not worth pursuing now

- Tensor-parallel attention (vLLM's layout): needs the KV on both GPUs; ~36 GB at six agents ×
  400k does not fit beside the pinned hot set (`context-parallel-attention.md`).
- Context-parallel attention: phase-0 kernels built and tested; decode attention is a fixed
  512-key gather per row, so splitting it saves ~5 % net — not worth the remaining phases.
- Two-chunk prompt pipelining, two-lane decode, owner divisor, larger chunks, bigger cold ring:
  measured, no gain (ledger).

## Recommended order

1. Indexer/attention multistream overlap (lossless), then the MLI alternate-layer reuse behind a
   flag with the quality gate — both cheap, both target the single biggest long-context cost.
2. Attention-segment CUDA graphs for decode plus the deferred miss check — the decode idle.
3. Tree speculation for the DSpark drafter — the largest decode upside, multi-day.
4. Peer push + FP8 staging for prompts — PCIe time.

Sources: vLLM DeepSeek-V3.2 tracking issue #31473; vLLM blog "vLLM Tops the Artificial Analysis
Leaderboard" (May 2026); vLLM CUDA Graphs design doc; Multi-layer Indexer (arXiv 2611.03768);
ADIndex (arXiv 2611.12956); C2T tree construction (arXiv 2502.13652); LK Losses (arXiv 2602.23881);
Fiddler (ICLR 2025), KTransformers (SOSP'25), Apex (arXiv 2610.23006), AdaOffload (2611.10219),
PDScope (2610.39216); MoE-Prism (2510.19366); "Every μs Matters" (2607.16100);
local-inference-lab/rtx6kpro PCIe one-shot all-reduce; DeepSeek-V4.1-Flash paper (2609.19969).

## Night summary (2026-11-30, 03:00)

| Item | Outcome |
|---|---|
| 1 indexer | Already shared across layers by the architecture; closed. |
| 2 decode host syncs | `DS4_RESIDENT_NOWAIT` built, bit-identical, flat; decode floor is expert weight reads. |
| 3 tree speculation | Attention kernel done and tested; Markov branching, CSA2 pair compression of tentative rows, Engram per-node contexts and ring compaction remain (design doc). |
| 4a FP8 staging | Not applicable: the S8B input is Hadamard-transformed per expert (`had_in(x, suh[e])`) before quantization, so there is no per-token quantized form to stage; an FP8 round-trip before the transform would change precision. |
| 4b peer push of sums | The collect already runs on the transfer stream overlapped with the owner's kernels; a remote-store kernel would move the same bytes on the peer's critical path. Not pursued. |
| 5 CPU cold experts | The recipe's own runtime (`cpuexp`, mailbox + AVX-512 kernels) exists, but its README pays off "from about 180 GB/s on the full socket" with 42-core pools; on this 24-core host the recipe's authors measured CPU prefill experts 15–30 % slower than PCIe (`EXL3_CPU_EXPERTS_PREFILL=0` in the deployed vLLM recipe). Not pursued. |


## Morning addendum (2026-11-30, 03:30)

- Round 21 (`DS4_GPU_EMBED=1`): the token embedding gather moved to the GPU from a pinned table — the host conversion + 160 MiB upload was 37 ms of every 8k chunk with both GPUs idle. Fresh 60k / 196k 7.78 / 21.68 → 7.49 / 20.95 s, bit-identical.
- Round 22 (`DS4_FUSE_RESIDUAL=1`): expand + next-branch prepare fused (one pass over h fewer): 7.52 / 20.86 → 7.44 / 20.59 s, bit-identical.
- New per-chunk host timers (`embed`, `engram_wait`, `engram_apply`, `move20`, `hc_attn`, `expand`, `tail`) account for the whole chunk now; timers around sync points report GPU queue drain, so size candidates from nsys.
- The fresh profile: both GPUs idle only 4 % of a prompt chunk; one GPU alone 51 % (decode: 59 %). Item 4 (one-shot push) and the dense-wire question are closed: `DS4_HEAD_PARALLEL_PREFILL=0` is 17–23 % slower, `DS4_TP_DENSE=0` is invalid above chunk 512. The remaining structural lever is session-homed attention with one merged expert pass: `session-parallel-attention.md`.

## Day addendum (2026-11-30, 10:30–13:30): two homes built, host-side levers measured

- Two-home decode implemented end to end (`DS4_HOMES=2`, `DS4_HOMES_MERGE=1`): exact (60/60 outputs identical) but −11–13 % at C4/C6. One host thread issues ~100 small kernels per layer per GPU and each lane's GPU time ≈ its issue time, so the lanes never overlap. Default off; `docs/session-parallel-attention.md`.
- Host stalls on the single path (2 cudaMalloc/cudaFree per layer, ~30 synchronous copies per step, cudaMemGetInfo per layer) were all fixed or bypassed and all **flat** at C4/C6: pool size classes + eviction (`DS4_POOL_CLASSES`), pinned H2D ring (`DS4_PINNED_H2D`) — the GPUs are the critical path during the owner-only phases.
- Fused GEMV (`DS4_FUSED_GEMV`): bit-exact but 4–5 % slower (serial last-CTA split sum, FP32 B operand). Default off.
- Standalone cold-weight GEMV benchmark (`/tmp/gemvbench/bench2.cu`, idle GPU 1): the production `mx_project` reaches 0.9–1.0 TB/s on the big projections (18–23 µs each); prefetch variants do not help; more splits +10 %. In production the same launches take 33–49 µs (p50), i.e. ~2× slower than standalone — bursty small-kernel load at stock clocks. A kernel rewrite is worth ≤ 2 % of the step.
- Decode kernel time per layer per device is ≈ 2.0 ms of the 3.6 ms layer: experts 0.95 ms (≈55 % of HBM peak), dense GEMVs 0.29, attention 0.24, hyper-connection dots 0.11. The remaining structural lever stays the two-home overlap, which now needs a host thread per home (or far fewer launches) to pay off.
