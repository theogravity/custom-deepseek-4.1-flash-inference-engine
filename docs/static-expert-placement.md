# Design: static expert placement with pinned host experts (single layout)

Status: implemented and measured (2026-11-29); deployed as round 19 after the gate. Phases 0–3 done; the cold experts go through a DMA staging ring rather than PCIe-reading kernels (see Findings), prompt groups are one S8B group per device per layer, and the peer pre-reduces its outputs per token. Target: close the long cold-prompt gap to the
local vLLM recipe (fresh 196k 24 vs 18.6 s; 26–32 s after decode) without giving up the
expert-parallel decode that beats it (604 / 574 vs 450 / 535 tok/s at 4 / 6 streams).

## What vLLM does that we do not

The recipe never moves an expert at run time:

- 10,064 of the 15,360 routed experts (66%) live permanently in VRAM as TP2 shards;
  5,296 (34%, 70 GB) live in **pinned host RAM**, chosen once from routing counts of agentic
  sessions (`plans/plan-1017-agent30-c512.json`: 4.4% of decode routings hit a host expert).
- Each MoE layer runs the VRAM experts on the main stream and the host experts on a **side
  stream with an SM budget** (32 SMs in decode, 64 in prefill) whose kernels read the weights
  **over PCIe** (UVA, zero copy). A 512-slot VRAM cache holds the host experts recent decode
  steps used most.
- One weight layout for prefill and decode. Nothing is uploaded, evicted or re-cut per chunk.

Our engine instead runs an LFU cache in **two layouts**: full-format slots (parity-partitioned,
expert-parallel decode) and TP2 rank shards (prompts). Every prompt after decode re-cuts ~10k
shards per chunk (first chunk 2.5 s instead of 1.0), steady chunks still upload ~2k shards
(VRAM cannot hold full slots and shards), decode reloads what prompts displaced, and the
non-resident 21% are fetched from the page cache or NVMe at ~9 GB/s on every miss.

## Decision: one layout = full slots, expert-parallel for prefill too

Two single-layout options:

| | TP2 shards everywhere (vLLM) | Full slots everywhere (proposed) |
|---|---|---|
| Decode | new half-width `project` kernels + all-reduce per layer; throughput unknown (vLLM: 450 / 535) | unchanged (604 / 574), already GPU-routed |
| Prefill | existing TP2 rank path, no re-staging | existing pre-TP2 full-slot path: S8B `recipe_group<intermediate>`, staged peer copies; parity split instead of width split |
| Per-chunk traffic | x broadcast + partial-sum collect | x broadcast + half the rows' outputs collected |
| Residency per GPU | half of every resident expert | every other expert whole; same bytes |
| Work | large (decode path rewrite) | moderate (prompt path exists; fix its intermittent fault, add pinned host experts, static plan) |

Full slots keep the decode we already win with and reuse code that exists; the only new
kernel work is none (the S8B kernels and `project` kernels read any pointer, including pinned
host memory). Expert-parallel prefill balance is the parity split (192 / 192 experts per
layer; token counts within a few percent).

## Memory plan (per GPU, 97.9 GiB)

| | Today | Proposed |
|---|---:|---:|
| Expert cache limit | 88 GiB (LFU, two layouts) | 67 GiB static hot set (5,032 full slots) + 3.3 GiB cold-expert cache (256 slots) |
| Freed | — | ~18 GiB for KV, prompt transients, scratch (no more `capacity()` oscillation) |

Host RAM: 70 GB pinned cold experts + ~100 GB Engram page cache + ~12 GB process ≈ 185 GB,
inside the 214 GB the user allows (32 GB reserve). The hot experts' host pages are never read
after startup and can leave the page cache (today's `cold` policy already does this).

## Phases (each shippable and measured on the agent-turn, cold-prompt and C4/C6 protocols)

0. **Plan and feasibility** (now). Reuse vLLM's expert ids as the initial cold set (same model,
   same agentic workload; the ids are model-level). Retest the S8B kernels on full slots now
   that the free races are fixed (their one fault was intermittent and sync-sensitive). Add
   `DS4_EXPERT_STATS=<file>`: per (layer, expert) routing counts split decode / prefill, to
   build our own plan later (`tools/make_plan.py`).
1. **Pinned cold experts for prompts.** At startup, copy the cold set into `cudaHostAlloc`
   buffers (full layout, 70 GB; ~1–2 min from NVMe, restarts are rare). In the full-slot prompt
   path a cold expert's job points at its pinned buffer and runs on a side stream (event-ordered
   with the main stream) instead of being uploaded into a slot. Measure chunk time vs today's
   uploads (8k chunk: 1,012 uploads ≈ 1 s).
2. **Static hot set.** Load the hot set into full slots at startup and pin them (never
   evicted). Replace the LFU for hot experts with a fixed table; keep a small LFU cache for cold
   experts hot in decode (vLLM's 512-slot idea). Remove `capacity()` evictions for transients
   (headroom is now real).
3. **Prefill on full slots for every prompt** (`DS4_FULL_TAIL_ROWS` → unlimited) with the S8B
   kernels; the TP2 rank path and shard-from-full become a flag, then go away. Warm == fresh.
4. **Tune**: side-stream SM budget, cold cache size, plan from our own routing counts
   (`DS4_EXPERT_STATS`), decode use of pinned cold experts vs the small cache.

## Expected outcome

Per 8k chunk: attention + dense ~0.53 s (unchanged), experts ~0.3 s (S8B at full width on half
the experts, no uploads), cold experts over PCIe overlapped on the side stream → ~0.85–0.9 s,
same fresh or after decode: 196k ≈ 21–22 s always (today 24 fresh / 26–32 after decode; vLLM
18.6). Agent-turn tails lose their NVMe-bound misses (4k tail ~1.0 → ~0.6 s). Decode unchanged
or better (no reloads after prompts).

## Findings so far (2026-11-29)

- Kernels reading the cold experts' weights straight from pinned host memory are latency-bound
  (~5 GB/s effective), on the main stream or on a capped side stream alike: an 8,192-row chunk
  spent ~3 s on 2,471 cold layer-experts. vLLM's cold-expert kernels are built for that access
  pattern; ours are not, so cold experts are instead DMA'd from pinned memory into a 256-slot
  VRAM staging ring on a copy stream (PCIe-rate streaming) and the S8B kernels run from VRAM on
  the side stream, batch-pipelined (copies of batch k+1 overlap the kernels of batch k).
- vLLM's cold set is a poor fit for our traffic: 17.3% of our decode routings land on it (4.4%
  on the sessions it was built from), while the 10,064 most-routed experts of our own counts cover
  99.8% of decode routings. `DS4_EXPERT_STATS` + `tools/make_plan.py` build a local plan; with
  the 82 GiB cache limit the hot set can be ~12,600 experts (18% cold) instead of 66%.
- Pinning 70 GB shrinks the page cache the LFU churn still depends on, so phase 1 alone looks
  worse than the baseline; only the combination (pinned hot set + ring) is meaningful.
- The layout changes the prompt arithmetic, not its correctness. The same greedy request gives
  one byte-exact answer per prompt kernel family: TP2 rank shards (a fresh boot, nothing resident
  yet), full-slot `project` kernels (a warm production server) and full-slot S8B (this layout).
  Preloaded slot bytes verified against fresh uploads (1,046 of 10,460, 0 mismatches); decode
  reproduces a fresh-boot answer exactly when given that boot's prompt KV; layer-boundary syncs
  and `CUDA_LAUNCH_BLOCKING=1` change nothing. A fresh-boot baseline is therefore the wrong
  yardstick for bit-identity — compare like with like.
- Decode is not slower, it is faster when the two arms start from the same state (prefix tier
  cleared, 7 waves, median of waves 2–7): with the drafter C4 503 / C6 545 vs 480 / 475 for the
  production config; without the drafter 337 / 392 vs 328 / 360. The earlier "522 vs 605" and the
  shipped 605 / 574 depend on the persistent prefix tier: its stored C4 prefixes make the model
  write code-heavier edits (3.7 kB code / 1.3 kB reasoning per edit vs 3.0 / 2.0 with fresh KV),
  which the drafter accepts far more often. The static layout's prefix namespace is separate, so
  against that tier it shows 518 / 538 — output text, not engine speed.
- Found while gating: resident decode launched a GPU's expert kernels even when that GPU had no
  routes for the layer, running stale or (right after a descriptor-storage growth) uninitialized
  descriptors — a deterministic Xid 31 after a 7.3k-token prompt on every image back to 18c.
  Fixed (`300290c`), shipped as round 18d before this layout.

## Risks

- PCIe-read kernels for cold experts: ~50 GB/s per GPU; a chunk touching all 2,648 cold experts
  per GPU streams 35 GB ≈ 0.7 s — must overlap with the hot-expert work on the main stream, as
  vLLM does with its SM budget; otherwise fall back to uploading cold experts with >N rows.
- Plan mismatch: a cold set tuned on other sessions can put a hot expert on the host; the
  cold-expert cache and `DS4_EXPERT_STATS` are the mitigations.
- Pinned 70 GB reduces the page cache for Engram and the prefix RAM tier; measure Engram
  residency after a day of traffic.

## Device-built descriptors (2026-11-29, late)

`DS4_GPU_PROMPT_DESC=1` moves the per-layer descriptor construction to the GPUs: `pd_block_count`
(per 128-token block, per-expert counts and per-token peer-route counts), `pd_scan` (one block:
expert prefixes, hot/cold classification by slot presence, job layout, token offsets, a dummy slot
for padding) and `pd_scatter` (rows in expert-major, token-ascending order with rank-ordered
output slots — the host's exact order — plus the peer's `ids`/`slot`/`zero` reduce metadata).
Counts and cold rows come back through pinned mirrors; the cold rows run through the existing
ring path (`launch_cold_rows`). It reproduces the host path byte for byte. It did not make
prompts faster: with four slices the host's descriptor work was already hidden behind the GPU,
and launching the groups before the counts (padded to upper bounds) costs more in the per-row
kernels than the wait it removes. The remaining idea is a first group at a lower-bound row count
launched immediately and a remainder group after the counts.

## Where the remaining time goes (2026-11-29, end of day)

Decode (C6 profile on round 20d): kernels 66–67 % busy per GPU, copies 7 %, both idle 4 %, and
**one GPU idle while the other computes 42 %** — per layer the owner runs attention and dense
while the peer waits, then both run their experts. Everything cheaper has been tried: two-lane
interleaving (396 / 432 vs 480 / 502), speculative width, GPU-resident routing (in), the
empty-side fix (in). Splitting decode attention across GPUs needs the KV on both (35 GB per
GPU at full load — not available next to the pinned hot set); splitting the decode dense GEMVs
would pay more in synchronization than it saves at ~30 rows. Prompts: the per-layer chain
router → experts is GPU-bound; host descriptor work is already hidden (device-built descriptors
changed nothing), the peer branch is the critical path (moving experts to it was slower).

The one change that removes the alternation and balances both prompt and decode is the layout
vLLM uses: every hot expert stored as **two rank shards, one per GPU** (same 65 GiB per GPU as
today's full slots split by parity), with both GPUs working on every expert of every layer and a
small all-reduce per layer. The TP2 rank-shard prompt path exists (rounds 9–13) and would run on
pinned shards instead of re-cut uploads; decode would need a TP expert path (each GPU runs its
half of each routed expert, then the halves are summed) in place of expert-parallel decode. Both
GPUs then see the same kernel sequence per layer, so attention/dense/router on the owner no
longer leave the peer idle. Expected: decode toward vLLM's 547 at C6 and above it at C1/C4
(we keep the drafter and the GPU-resident routing), prompts toward 15 s at 196k. Cost: a
multi-day change (shard layout for the pinned hot set and cold plan, TP decode kernels and
collectives, new gates). Not started.

