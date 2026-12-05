# Allocator flags on the 404k coding fixture: lazy capacity +7% (2026-12-05)

TODO item 1, step 3 (first experiments before building the decode arena). Questions: (1) how many pooled scratch buffers does a 404k coding decode step allocate, of what size, and how much of that would an arena have to hold? (2) Do the existing allocator flags that were flat or negative on essays in rounds 34–36 (`DS4_RECLAIM_MIN_MIB`, `DS4_LAZY_CAPACITY`, `DS4_POOL_CLASSES`) help on the coding fixture, where the [profile](profile-coding-404k-20261205.md) found 852 `cudaFree` and 490 `cudaMalloc` per step?

**Answer: `DS4_LAZY_CAPACITY=1` wins in three of three A/B/A pairs.** Coding median upstream was 299.8 / 299.4 / 297.7 tok/s against neighbouring controls of 275.2–282.1 (+5.5% to +8.5%). The 25k C6 check was 558.5 / 561.1 / 564.5 against 532.1–537.4 (+4.1% to +5.9%). Outputs were hash-identical, prime time did not change, and the host forward time fell from ~80.5 to ~74.2 ms per step. The lazy arms' lowest measured wave (293.7) was above the highest wave of any control (289.6). The cost is memory margin: in the 25k phase after the coding waves, free VRAM fell to 18–94 MiB in all four lazy boots, against 162–1,008 MiB for the controls. There was no OOM retry beyond the controls' two, and no error or Xid. Both reclaim floors are strongly negative (64 MiB −12% to −14%, 256 MiB −45%). Both pool-class modes are flat on coding and lower on 25k (−2% to −4%). Lazy plus decode-only classes gives the same coding gain, about half the 25k gain, and more 25k margin (134–446 MiB). No GPU fault occurred in 18 boots, so no core was written.

## Method

- Image `ds4-flash-rs:latest` (`dc75087`, `sha256:e5e1c374…`), harness `production.env`, `NO_RESTORE=1`, GPUs 1 and 2 at 600 W (`*.meta`). Every boot added `DS4_STEP_TIMING=1`. This is a diagnostic that only sums host timers and logs once per 256 steps. It was set identically in all arms, so the host draft/forward/finish split is available everywhere. Fresh boot and an empty prefix tier for every arm (`server_up` wipes the harness prefix directory).
- GPU core dumps on every boot via `DS4_EXTRA_COMPOSE="-f /tmp/ds4-alloc-flags-core.yml"` (copy: `core-compose.yml`): `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, `CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory` (no `skip_abort`), `CUDA_COREDUMP_FILE=/prefix/core.%h.%p`. `docker exec … env` confirmed the settings in every container (`*.meta`). No Nsight.
- Per boot (`arm.sh`): cold coding prime `six_streams.py --seed 26611502719397 --input 404000 --output 128`. Then `long_decode.py --histories results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 6` (one warm-up wave and six measured waves). Then the 25k C6 check on the same boot (`SERVER=external CLIENTS=6 decode.sh`, `edit_scaling.py --clients 6 --waves 5 --vary 7`, first wave warm-up). Free VRAM was sampled every 2 s, native `/metrics` every 30 s, and the server log was saved with timestamps. A fault check (`error 700`, `terminating worker`, `illegal memory`, or a kernel Xid count above the baseline of 11) would have stopped the session and saved any `core.*`.
- Order: session 1 `S0-alloctrace, C1, X1-rm64, X2-rm256, C2, X3-lazy, X4-pc1, C3, X5-pc2, C4` (03:50–05:22 PST). Session 2 `C5, X3b-lazy, X6-lazy-pc2, C6, X3c-lazy, X6b-lazy-pc2, C7` (05:22–06:24). Then one sizing boot under the winner, `S1-lazy-alloctrace` (06:24–06:35). Both sessions ran in one morning, back to back. Session 2 is a separate bracketed replication, not a different day.
- Metric: the median over the six measured waves of upstream (`aggregate_decode_tok_s`) and whole-wave (`wall_tok_s`) rate, as in the gap report. 25k C6 is the mean of the four measured `shared_tok_s` waves. VRAM minima are split by phase (`vram_phases.py`; sample times are interpolated between the stamps in `.meta`, so phase edges are ±2 s).
- `DS4_POOL_CLASSES=2` exists in this image (`pool_classes_decode()`: size classes for decode allocations only), so both modes were tested.

## Sizing the decode transients (`DS4_ALLOC_TRACE=1`)

`DS4_ALLOC_TRACE=1` logs every 20 s the 15 call sites with the most transient-pool misses. A pool miss is a fresh `cudaMalloc` (plain scratch; async transients are off in production). Each site gets a count and its largest capacity in f32 elements. Steps per window come from the `step-timing` lines (9.60 steps/s at 404k, 11.3 at 25k on the trace boot). The trace costs ~2% (271.2 against 275–282 in the controls) and did not change outputs. Raw tables: `sizing-S0.txt` and `sizing-S1-lazy.txt`.

| Per step (top-15 sites) | 404k coding, production | 404k coding, `LAZY_CAPACITY=1` | 25k C6, production | 25k C6, `LAZY_CAPACITY=1` |
|---|---:|---:|---:|---:|
| Fresh allocations | **704** (678–747 per 20 s window) | 456 (−35%) | 181 | 109 (−40%) |
| Per layer (÷ 40) | 17.6 | 11.4 | 4.5 | 2.7 |
| Bytes allocated, upper bound (count × site max) | ≤ 6.0 GiB | ≤ 4.1 GiB | ≤ 3.8 GiB | ≤ 2.4 GiB |

At 404k the profile's nsys count (490 `cudaMalloc` per step inside the attention range) is consistent with these 704 per step over all ranges. Per call site at 404k (mean of five measured-wave windows):

| Site (caller chain) | Allocations per step | Largest buffer (MiB) | Scope |
|---|---:|---:|---|
| `attention::project < forward_group < batch::attend` | 122.2 | 10.5 | per layer, ~3 per layer |
| `attention::forward_group < batch::attend` | 117.6 | 10.5 | per layer, ~3 per layer |
| `moe::shared < forward_resident` | 80.3 | 1.6 | per layer, 2 per layer |
| `residual::expand_prepare < schedule` | 79.9 | 1.6 | per layer, 2 per layer |
| `attention::apply_span < forward_group` | 44.3 | 0.9 | per layer |
| `residual::projection < expand_prepare` | 43.5 | 0.01 | per layer |
| `attention::project < select < apply_span` | 36.0 | 1.0 | per layer |
| `moe::forward_resident < moe::forward` | 34.6 | 6.3 | per layer |
| **`attention::device_select < select`** (indexer scores/top-k) | 28.9 | **46.4** | per indexed layer |
| `moe::forward < forward_dev < schedule` | 27.5 | 9.8 | per layer |
| `attention::project < draft::propose_many` | 22.4 | 0.9 | drafter |
| **`api::scheduler::schedule`** (step-level) | 21.3 | **41.4** | per step |
| `draft::propose_many < schedule` | 20.8 | 20.7 | drafter, per step |
| `attention::project < forward_group < forward_dev`, `forward_group < forward_dev` | 16.7 | 8.0 | per layer (few) |
| `attention::project/append_source` | 8.5 | 0.1 | per layer |

Distribution: about 85% of the allocations are ≤ 10.5 MiB, but most of the bytes are in four large kinds of buffer: indexer selection (46 MiB), step-level scheduler buffers (41 MiB), drafter buffers (21 MiB) and attention projections (10.5 MiB). At 25k the sizes shift. The attention buffers grow to 38 MiB with ~63 rows, and the scheduler buffer reaches 148 MiB, but there are 4× fewer misses because the pool is reclaimed less often.

**Arena sizing (estimate, not measured as a peak).** The trace records misses, not concurrent live bytes, so no true high-water mark is available. Upper bounds from count × largest size: the per-layer working set is ≤ ~155 MiB at 404k (6.15 GiB per step ÷ 40), dominated by the indexer's 46 MiB and ~6 × 10.5 MiB of attention buffers. Step-scoped scheduler and drafter buffers add ≤ ~1.3 GiB if all of a step's buffers were live at once, and are probably much smaller in practice. A per-GPU decode arena of **~0.5–1.5 GiB** (sized at the 25k shapes for the largest buffers: 48 MiB indexer, 38 MiB attention, 148 MiB scheduler) would cover these sites. That is the same order as the 1 GiB expert headroom, so the expert cache would lose 0.5–1.5 GiB (~40–110 full slots per GPU). The implementation branch should measure true peak live bytes (a pool high-water counter) before fixing the size.

**What lazy capacity leaves.** With `DS4_LAZY_CAPACITY=1`, a layer whose experts are all resident skips `capacity()`. About a third of the 404k misses disappear (704 → 456 per step). The remaining layers have a miss (0.75 per layer on average at 404k), still call `capacity()`, and still reclaim the pool. The arena is therefore still worth building: lazy capacity takes ~6 ms of the 15–22 ms the profile estimated for lever 1.

## A/B/A results

Coding: median of measured waves 1–6. Δ is against the two neighbouring controls, in order. 25k C6: mean of four measured waves. Hashes: the coding rows matched the gap report's A1 hashes (`330a1176 61e41661 206acbcb c9d782ad 5030dfb0 185f7089`) in all 7 waves × 6 clients of every arm (42/42). The 25k rows were identical in every arm (`ef32e79f 84a2d8c9 780e7ece 8c521acc 807d203e aeaae55a`). All 19 saved prime histories, including the vllm-gap A1 file, were byte-identical (`prime-histories.sha256`).

| Arm | Flag | Prime (s) | Coding upstream / whole wave | Δ upstream vs neighbours | Host draft / forward ms per step | 25k C6 | Δ 25k | Min free MiB GPU 1 / 2: prime · coding · 25k |
|---|---|---:|---:|---:|---:|---:|---:|---|
| S0 | `DS4_ALLOC_TRACE=1` (sizing) | 213.1 | 271.2 / 268.8 | (diagnostic) | 8.3 / 83.0 | 533.8 | | 736/832 · 954/710 · 1012/940 |
| C1 | control | 213.4 | 275.2 / 272.0 | | 7.9 / 80.3 | 533.8 | | 832/656 · 594/900 · 912/704 |
| X1 | `RECLAIM_MIN_MIB=64` | 220.9 | **241.4** / 239.7 | −12.3 / −14.0% | 14.0 / 82.6 | **469.1** | −12% | 516/524 · 516/394 · 782/746 |
| X2 | `RECLAIM_MIN_MIB=256` | 219.7 | **150.6** / 150.0 | −45.3 / −46.4% | 42.3 / 122.5 | **482.7** | −9.5% | 276/514 · 910/802 · 670/990 |
| C2 | control | 211.8 | 280.8 / 278.6 | | 7.8 / 80.4 | 532.9 | | 384/800 · 418/828 · 868/402 |
| X3 | `LAZY_CAPACITY=1` | 213.1 | **299.8** / 297.5 | **+6.8 / +8.5%** | 8.1 / **74.1** | **558.5** | +4.8 / +4.1% | 352/688 · 728/754 · **20/60** |
| X4 | `POOL_CLASSES=1` | 214.1 | 276.2 / 273.5 | −1.6 / 0.0% | 8.0 / 81.0 | 514.3 | −3.5 / −4.1% | 510/330 · 834/866 · 84/266 |
| C3 | control | 212.3 | 276.3 / 273.8 | | 7.8 / 81.0 | 536.5 | | 330/850 · 594/774 · 968/898 |
| X5 | `POOL_CLASSES=2` | 212.9 | 275.4 / 272.8 | −0.3 / −0.9% | 8.0 / 81.5 | 524.7 | −2.2 / −2.4% | 672/886 · 596/704 · 1002/564 |
| C4 | control | 212.6 | 277.9 / 274.6 | | 7.8 / 80.6 | 537.4 | | 566/920 · 800/588 · 162/818 |
| *session 2* | | | | | | | | |
| C5 | control | 213.1 | 277.7 / 275.0 | | 7.8 / 80.6 | 532.1 | | 520/668 · 732/808 · 874/446 |
| X3b | `LAZY_CAPACITY=1` | 213.0 | **299.4** / 297.0 | **+7.8 / +6.4%** | 8.1 / **74.1** | **561.1** | +5.5 / +5.3% | 998/360 · 756/762 · **20/94** |
| X6 | `LAZY_CAPACITY=1 POOL_CLASSES=2` | 212.6 | 296.8 / 294.4 | +6.9 / +5.5% | 8.2 / 74.7 | 545.6 | +2.5 / +2.4% | 358/852 · 804/702 · 238/446 |
| C6 | control | 213.2 | 281.4 / 278.3 | | 7.8 / 79.8 | 532.8 | | 324/852 · 596/684 · 1008/504 |
| X3c | `LAZY_CAPACITY=1` | 213.0 | **297.7** / 295.2 | **+5.8 / +5.5%** | 8.2 / **74.5** | **564.5** | +5.9 / +5.2% | 366/698 · 766/752 · **52/20** |
| X6b | `LAZY_CAPACITY=1 POOL_CLASSES=2` | 213.0 | 299.6 / 296.4 | +6.5 / +6.2% | 8.2 / 74.2 | 553.2 | +3.8 / +3.1% | 824/870 · 614/496 · 134/138 |
| C7 | control | 212.8 | 282.1 / 279.4 | | 7.8 / 80.2 | 536.4 | | 56/860 · 722/848 · 988/472 |
| S1 | `LAZY_CAPACITY=1 ALLOC_TRACE=1` (sizing) | 213.2 | 296.8 / 293.6 | (diagnostic) | 8.1 / 75.1 | 563.1 | | 406/860 · 746/736 · **18/56** |

Controls: coding 275.2–282.1 (mean 278.8, spread 2.5%), 25k 532.1–537.4. Lazy waves (1–6) ranged 293.7–303.9, and control waves 272.4–289.6. Every arm had the same two `MoE allocation OOM resource=pooled-scratch … recovery=retry` lines at the coding-to-25k transition (X1 and C5 had 3, X2 had 1, X4 had 0), and none failed.

Host step split, coding waves (`step-timing`, 4 windows of 256 steps each): sessions per step 5.2, base rows 6.9 and draft width 35.8 in every arm, so the rows did not change. Lazy capacity cuts the host forward time from 79.8–81.0 to 74.1–74.5 ms per step (−6.3 ms, −8%). That matches the throughput gain and is about a third of the profile's 15–22 ms estimate for the whole churn. The reclaim floors make the step slower through both the drafter (14 and 42 ms) and the forward pass (82.6 and 122.5 ms): with buffers below the floor kept, the expert cache loses room and the drafter's pinned experts and the target's experts thrash. X1's waves fell from 267.7 to 228.4 within the arm.

## Decisions

| Flag | Coding | 25k C6 | VRAM | Decision |
|---|---|---|---|---|
| `DS4_RECLAIM_MIN_MIB=64` | −12 to −14% | −12% | prime/coding minima ~400–520 | **Rejected.** Keeping all small transients (every decode site is < 64 MiB) takes room from the expert cache, the drafter's step time doubles and waves decay. Same direction as the essays in round 36 at 128 MiB. |
| `DS4_RECLAIM_MIN_MIB=256` | −45% | −9.5% | | **Rejected.** Also keeps the prime's prompt-sized leftovers (the round-36 failure mode, worse here). |
| `DS4_POOL_CLASSES=1` | flat (−1.6 / 0.0%) | −3.5 to −4.1% | 25k minimum 84 MiB | **Rejected** (no coding gain, 25k beyond −3%; it also costs fresh 196k prompts +6% per round 24). |
| `DS4_POOL_CLASSES=2` | flat (−0.3 / −0.9%) | −2.2 to −2.4% | | **Rejected** (flat). |
| **`DS4_LAZY_CAPACITY=1`** | **+5.5 to +8.5% in 3/3 brackets** (two sessions) | **+4.1 to +5.9%** | **25k-phase minima 18–94 MiB in 4/4 boots** (controls 162–1,008) | **Accepted on throughput: promotion material, pending memory qualification.** |
| `DS4_LAZY_CAPACITY=1 DS4_POOL_CLASSES=2` | +5.5 to +6.9% in 2/2 | +2.4 to +3.9% | 25k-phase minima 134–446 MiB | Accepted as the fallback if lazy alone fails the memory gates. Same coding gain, about half the 25k gain, more margin. |

**Why lazy capacity helps here but was flat on essays in round 35.** Round 35 measured +1% on 6 × 400k essays (162.7 / 163.7 vs 160.3 / 162.8) under an older image with a different bottleneck mix: async transients had just been rolled back, the drafter landed 0.8 tokens per round on prose, and essays miss ~32 experts per step. On the coding fixture the step verifies ~41 rows with 4.1 tokens accepted per round. The per-layer `cudaMemGetInfo` + reclaim + re-`cudaMalloc` sits on the critical path of a host-bound step (both GPUs idle 48%), so skipping it on all-resident layers shows up directly as step time.

## Promotion recommendation (for the orchestrator; production unchanged)

`DS4_LAZY_CAPACITY=1` is promotion material on throughput. It won in three of three brackets across two sessions: coding median 299.8 / 299.4 / 297.7 against neighbouring controls 275.2–282.1 (mean +7.0%), and 25k C6 558.5 / 561.1 / 564.5 against 532.1–537.4 (+5.2%). Outputs were hash-identical (coding 42/42 against A1, 25k identical), prime time was unchanged (213.0–213.1 s), and there were no extra OOM retries, no errors and no Xid. It is a runtime flag that already exists in `latest`, so promotion needs no image change.

Before promotion it should pass the memory gates, because it removes the headroom check on all-resident layers. In the 25k phase after the 404k waves, free VRAM fell to 18–94 MiB on one or both GPUs in all four lazy boots. The deployed 1 GiB expert headroom is enforced only when `capacity()` runs, and lazy skips it unless a layer misses. Prompt-path faults have correlated with pressure before (round 47). Suggested gates: the cold 400k needle gate, `mixed.sh`, the round 65/66 Pi replay and cold six-client burst, and a 400k essay A/B/A (round 35 was flat there; it must not regress). If the margin is unacceptable, `DS4_LAZY_CAPACITY=1 DS4_POOL_CLASSES=2` kept 134–446 MiB in the same phase with the same coding gain and +2.4 to +3.9% at 25k. A stricter variant (a lazy skip that still reclaims when the last measured free VRAM is below the headroom) would need a code change.

The decode arena (TODO item 1 step 3 proper) is still worth building on top of lazy capacity. 456 fresh allocations per 404k step remain (from 704), driven by the 0.75 misses per layer that still run `capacity()`.

## Faults and core dumps

None. 18 boots with core dumps enabled (no `skip_abort`), 18 cold six-client 404k coding primes (211.8–220.9 s), 126 coding waves and 90 25k waves. The kernel Xid count stayed at 11 from start to end. Every prefix-tier listing (`*.prefixls`) shows no `core.*`, and nothing was copied to `release-trace-core-20261205/`. The `.xid` files hold the last three kernel Xid lines, which are the deliberate pipeline-check lines from 01:48 PST. The coding prime has now faulted in 2 of 34 cold primes: 2 of 14 by the gap report, 0 of 2 in the profile boots, and 0 of 18 here.

## Receipts

[`results/agents/alloc-flags-coding-20261205/`](../results/agents/alloc-flags-coding-20261205/): `arm.sh` (one boot), `session.sh` (arm order, stop on fault), `core-compose.yml`, `runner.log`, `summarize.py` → `summary.jsonl`, `vram_phases.py` → `vram-phases.txt`, `alloc_sizing.py` → `sizing-S0.txt`, `sizing-S1-lazy.txt`, `prime-histories.sha256` (the 19 identical prime histories; the 8.6 MB copies were removed). Per arm: `.meta` (power limits, container env check, Xid before/after, phase stamps), `.prime.jsonl/.err`, `.jsonl/.err` (coding waves), `-c6-25k-c6.jsonl`, `-c6-25k.summary`, `-c6-25k.vram`, `.vram`, `.server.log` (timestamped; `step-timing` and `alloc trace` lines), `.metrics.jsonl`, `.metrics-final.json`, `.prefixls`, `.xid`.
