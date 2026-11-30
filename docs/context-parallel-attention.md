# Design: context-parallel attention and tensor-parallel dense (both GPUs in every layer)

Status: design, 2026-11-30. Not started. Follows `static-expert-placement.md` ("Where the remaining
time goes"): the remaining prompt and decode gaps to vLLM are the owner-only phases of each layer
(attention, dense, router, residual) during which the peer GPU idles — 42 % of a six-client decode
window, ~20 % of a prompt chunk.

## Why not the obvious (vLLM's) layout

vLLM runs tensor parallelism over everything and, for MLA, replicates the compressed KV on both
ranks. Here that does not fit: the KV record is 584 bytes per token per layer (fp8 latent + BF16
rope) plus a 132-byte indexer key, for the 21 full-attention layers (`FIRST_LOCAL_DECODER = 21`;
layers 21–39 keep a 128-token window): ~15 KB per token. Six agents at 400k tokens are ~36 GB,
which today sits almost entirely on GPU 1 (owner of layers 0–19) next to its 65 GiB pinned hot
set. Replicating it on GPU 2 needs ~36 GB that GPU 2 does not have. Sharding the experts across
GPUs (rank shards) changes nothing about this phase, measured and reasoned in the static-placement
doc.

## The layout that fits: shard the context, not the heads

Each GPU keeps the KV (latent + indexer keys) of **alternating 8192-token chunks** of every
session, for all 40 layers. Memory per GPU halves and is balanced (today GPU 1 carries all of it).
Attention for a set of query rows runs on both GPUs over their own keys and the two partial results
are merged (flash-decoding style: per row and head a running max, a sum and an unnormalized output).
The sparse indexer does the same: each GPU scores its own keys, keeps its local top candidates,
the two candidate lists are merged into the global top `TOP_BLOCKS` and each GPU attends its share.

Per layer and step the exchange is small: 30 rows × 64 heads × (512 + 2) floats ≈ 3.9 MB per GPU
in fp32 (half that in fp16) plus ~250 KB of candidate scores — ~1–2 ms per 40-layer step at
40 GB/s, against today's ~40 ms steps at six clients, and it replaces today's one-way owner
phase (attention ~0.35 ms per layer at 30 rows, while the peer idles) with two half-size
attentions in parallel.

Dense projections (q/kv/o, shared expert, router) become tensor-parallel on both GPUs with the
residual stream replicated: each GPU holds half of every dense weight for all 40 layers (dense is
a few GiB in total; per GPU it does not grow), the two halves are summed per layer. Experts stay
expert-parallel on the pinned full slots exactly as today (that split is already balanced and
weight-bandwidth-optimal); their per-token sums are exchanged symmetrically instead of collected
to an owner. Engram rows are gathered once on the host and uploaded to both GPUs. Nothing is left
that only one GPU does per layer.

## Phases (each gated: fresh 60k/196k, agent-turn tails, C4/C6 equal-state, needles, quality suite)

0. **Prototype the split-KV merge for decode.** *Started 2026-11-30: `ds4_attn_sparse_fast_partial`
   (the decode sparse-attention pipeline exporting per row/head maximum, divisor and unnormalized
   output; a pass without the sink uses -inf sinks) and `ds4_attn_merge`; the GPU test
   `cuda_sparse_fast_split_kv_merge_matches_single_pass` splits the selected records by parity and
   merges: worst diff 0.001–0.004 on outputs of magnitude 0.2–0.7 (BF16 rounding of differently
   associated sums), mean 5e-5–1.7e-4, at 1/9/30/61 rows. The indexer needs no new merge: the host already
   receives the per-row score vectors (`ds4_attn_scores`) and picks `best(row, TOP)` on the CPU,
   so two GPUs scoring their own keys just concatenate their vectors before the same top-k.
   Remaining: the exchange/merge timing on two GPUs (estimate: 3.9 MB per GPU per layer at 30
   rows in fp32, ~2–3 ms per 40-layer step; half in fp16).* Partial sparse-MLA attention over a key subset
   returning (m, l, O) per row and head, a merge kernel, and the candidate-list merge for the
   indexer. Measure the exchange and merge cost at 1/30/60 rows on both GPUs. Kill criterion:
   merged decode attention over two halves slower than today's single-GPU attention at 30 rows.
1. **KV placement by alternating chunk.** Prefill writes each chunk's latent/index keys to the
   chunk's GPU; the prefix tier stores and restores both halves; the live-disk swap moves whole
   chunks. Attention still computed by one GPU reading the remote half over PCIe (correctness
   first, slower) behind a flag.
2. **Context-parallel decode attention** using phase 0 on phase 1's layout; owner still runs the
   dense and MoE. Expect the alternation idle to drop from 42 % toward the dense-only share.
3. **Context-parallel prefill attention**: both GPUs compute partials over their chunks for the
   current chunk's queries (replaces head-parallel prefill, which reads the owner's KV over PCIe).
4. **Tensor-parallel dense + replicated residual**: dense weights of all layers sharded on both
   GPUs, router and norms computed on both, MoE sums exchanged symmetrically; the layer-range
   ownership (`Runtime::layer`) disappears from the prompt and decode loops.

Estimated effort: phases 0–2 one to two weeks, 3–4 another two to three. Expected outcome: decode
toward and past vLLM at six clients (today 481 vs 547; our one- and four-client lead is kept),
prompts toward vLLM's 15 s at 196k (today 22 s), and KV memory balanced across the GPUs, which
also raises the context the engine can hold before swapping.

## Risks

- Numerics: the merged softmax changes rounding; outputs will form a new class. Gate on needles,
  GSM8K/HumanEval and the class-comparison tests, not on bit-identity.
- The sparse indexer's global top-k after a two-way merge must equal the single-GPU top-k when
  scores are exact; ties must be broken identically on both GPUs (position order).
- Prefix-tier format change (two halves) needs a namespace bump; old entries stay restorable
  only through a conversion path or expire.
- The two-GPU exchange per layer adds synchronization points; the transfer-stream pattern from
  round 20d (events, no null-stream copies) is the model.

## Re-estimate after phase 0 (2026-11-30, 01:00)

Two facts change the arithmetic. (1) The KV rows are host-resident (`Rows.packed`) and mirrored to
whichever device asks (`Rows::on(dev)`), so placing halves on each GPU is an upload policy, not a
format change — phase 1 is cheap. (2) Decode attention is DeepSeek sparse attention: per row it
gathers a fixed `TOP = 512` selected records plus the 128-token window, independent of context
length. In the six-client profile attention and indexer together are ~11 % of each GPU's time and
the dense GEMVs ~8 %; that ~20 % owner-only share is what the peer idles on. Splitting attention
and dense across the GPUs can at best halve it (~10 %) and pays ~3.9 MB of partial-output
exchange per layer (~5 % of a step at six clients). **Net decode gain ≈ 5 %, not the 20–40 %
implied above.** On prompts, attention is already head-parallel and dense already TP; the
context-parallel split would only change what crosses PCIe.

The phase-0 kernels (`ds4_attn_sparse_fast_partial`, `ds4_attn_merge`, tested) stay in the tree.
The rest of this plan is not worth weeks for ~5 %.

## What the prompt profile says to do instead: pipeline two chunks

The prompt windows on round 20d show GPU 1 idle 24 % and GPU 2 idle 36 %, mostly one GPU
waiting for the other's phase of the same chunk (attention/dense on the owner, experts and
collect on the peer). Two prompt chunks in flight, interleaved layer by layer (chunk B's layer l
enqueued right after chunk A's layer l; B's attention attends to A's rows through the KV that
A's layer l appended on the same stream), fill those gaps: while the peer runs A's experts the
owner runs B's attention. Fixed costs per chunk are negligible against 8,192 rows, unlike the
two-lane decode. Prerequisite: the host must not block per layer, or B's enqueue waits behind
A's router read-back — exactly what the device-built descriptors (`DS4_GPU_PROMPT_DESC`, bit-
identical, in the tree) remove when combined with the count wait moved to the end of the layer
pair. Costs: a second set of transients (~5 GiB; fall back to one chunk above ~400k tokens),
cold-expert staging shared between the two chunks of a layer (the ring must serve both before
recycling slots). Expected: up to the measured idle, i.e. 196k from ~22 s toward ~17 s; decode
untouched. This is the next item; estimated a few days with the gate suite.

### Two-chunk pipelining: tried (2026-11-30, 01:10)

Implemented as `forward_layers_two_chunks` (`DS4_PIPELINE_PREFILL=1`) with a router prelaunch so
chunk B's attention is queued between chunk A's router and A's experts. Result: no gain (8,700 vs
8,855 tok/s on the same seed); the host's router waits halved but the owner GPU's own stream is the
critical path and its work is unchanged. Per-lane activation traces also show chunk A's layer-3
attention diverging once chunk B has run layers 0–2 between A's layers — some attention-cache state
is shared across layers in a way sequential chunks never exercise. Left off. The prompt-side gap to
vLLM is therefore kernel time on the owner (attention, dense, S8B experts, copies), not scheduling.

Likely cause of the layer-3 divergence under two-chunk pipelining (03:30): CSA2 shares one compressed
KV source between several layers (`group = (owner, ratio)`), and `finish_verify` shows the
compressor combines position pairs (`ratio == 2`) with a pending odd row carried between appends.
When chunk B's layer-l attention appends its rows to a shared source before chunk A's layer l+1
reads it, the pair straddling the A/B boundary and the pending-row state differ from the sequential
order, so A's later layers in that group see different compressed rows. Any interleaving of two
chunks would need per-chunk compressor state or group-boundary synchronisation.

