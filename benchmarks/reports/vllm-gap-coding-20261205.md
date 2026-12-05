# Native vs vLLM on the 404k coding fixture: vLLM leads by 55% (2026-12-05)

TODO item 1, step 1. Question: on the production workload (six agents, each with ~404k tokens of context, coding turns), does the native engine lead vLLM the way it does at 25k? And on the prose essay fixture, how much of vLLM's lead comes from draft acceptance (the released DSpark drafter) rather than engine structure?

**Answer: no.** On the 404k coding fixture vLLM decodes **430.4 tok/s against native 275.6 / 278.9** (median of six measured waves, upstream rate). That is **+55% for vLLM**, or +48% on whole-wave rate. Both engines accept about the same number of tokens per verification step, so the gap is step time: about 100 ms per native target pass against about 66 ms per vLLM step. On the essay fixture the engines were at parity in this session (native 176.9 / 171.4, vLLM 171.0). The released drafter (183.0) changed native acceptance by only 0.01 to 0.02 tokens per round, because the production confidence gate limits proposals on prose to about 1.15 tokens per round whichever drafter is loaded.

## Method

One session on 2026-12-05, 01:54 to 02:59 PST. Arms ran in order A1, B, A2, D. Host GPUs 1 and 2 were capped at 600 W each throughout (`nvidia-smi --query-gpu=index,power.limit` in every `*.meta`). The CPU socket cap was not changed; it is not readable without root and was not verified. Free VRAM was sampled every 2 s (`*.vram`).

- **Native (A1, A2, D):** `ds4-flash-rs:latest` (`dc75087`, `sha256:e5e1c374…`) with harness `production.env`, `NO_RESTORE=1`, and a fresh boot with an empty prefix tier for every fixture. GPU core dumps were enabled through `DS4_EXTRA_COMPOSE="-f /tmp/ds4-vllm-gap-core.yml"` (copy: `core-compose.yml`): `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, `CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory` (no `skip_abort`), `CUDA_COREDUMP_FILE=/prefix/core.%h.%p`. `docker exec … env` confirmed the variables in each container (`*.meta`).
- **vLLM (B):** the recipe as served by `model-cli switch dsv41-flash-exl3`: the same compose file `~/llm/models/dsv41-flash-exl3.yml`, started with `docker compose -f <that file> -f vllm-lmcache-fresh.yml up -d`. The only change was `DSV41_LMCACHE_DIR=/root/.cache/lmcache-vllm-gap-20261205`, a fresh and isolated LMCache disk tier, as in the Round 67 bracket. The default tier persists across runs and may already hold the essay prompts. `/v1/models` answered after 360 s, then one warm-up request was sent. The server was stopped with `model-cli stop`.
- **Coding fixture:** A1 created the histories with `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --save-histories histories.json` (cold prime). Then `tools/long_decode.py --histories histories.json --clients 6 --output 768 --rounds 6` ran one warm-up wave and six measured waves. Each wave appends a new coding instruction to all six ~404k-token transcripts. vLLM used the **same histories file** with `--external --chunk-size 64`. A2 re-primed with `--save-histories histories-A2.json` and then decoded on A1's `histories.json`. The A2 prime produced byte-identical replies and prompt digests to A1, so all three arms decoded identical token sequences. `/tokenize` on vLLM returned the frozen token ids for all six prompts (`all_prompt_sizes_match: true`).
- **Essay fixture:** `benchmarks/harness/long_ctx.sh` with `WAVES=3` (`WORDS=127000`, six ~401k-token contexts, prime, then three waves of six concurrent 800-token essays). `long_ctx.sh` has no separate warm-up wave.
- **D:** the essay fixture once with `DS4_DRAFTER=released` (k=5 default, no code-drafter overlay), passed as an `ENV=VAL` harness argument. All other settings stayed at production values, including `DS4_CONFIDENCE_THRESHOLD=0.4` and prompt/output lookup. `deploy/profiles/reference-drafter.yml` would also disable lookup and enlarge the prefix tier; this arm does not.
- Runner: `results/agents/vllm-gap-coding-20261205/arm.sh`. Summaries: `summarize.py`.

## Coding fixture: 6 × 404k, 768-token answers

Upstream / whole-wave aggregate tok/s. Wave 0 is warm-up.

| Wave | Native A1 | vLLM B | Native A2 |
|---|---:|---:|---:|
| 0 (warm-up) | 252.3 / 164.5 | 354.4 / 336.0 | 246.8 / 158.8 |
| 1 | 271.4 / 270.2 | 399.5 / 381.2 | 281.9 / 279.2 |
| 2 | 279.2 / 276.7 | 421.3 / 392.4 | 272.9 / 271.6 |
| 3 | 275.1 / 272.5 | 439.8 / 407.9 | 283.5 / 282.2 |
| 4 | 276.1 / 273.6 | 451.9 / 429.4 | 275.8 / 273.2 |
| 5 | 279.9 / 277.1 | 425.7 / 405.2 | 286.3 / 280.7 |
| 6 | 274.8 / 269.6 | 435.1 / 415.7 | 275.0 / 273.5 |
| **Median (1–6)** | **275.6 / 273.0** | **430.4 / 406.5** | **278.9 / 276.4** |
| Cold prime | 213.2 s | 472.5 s (cold wave 0, see below) | 214.7 s |
| Min free MiB GPU 1 / 2 | 558 / 606 | 1,138 / 1,140 | 320 / 342 |

vLLM / native bracket mean (277.3 / 274.7): **+55.2% upstream, +48.0% whole wave.** The native arms differ from each other by 1.2%. vLLM's waves rose from 400 to 450 over the session; that trend is about ten times the native wave-to-wave spread and leaves the conclusion unchanged.

Step structure, measured waves:

| | Native A1 | vLLM B |
|---|---:|---:|
| Target passes or steps per wave | 166 passes (all six rows) | 159–164 drafts per sequence |
| Tokens per sequence per step | ~4.6 | ~4.8 |
| Time per step | 99–102 ms | 64–71 ms |
| Decode window with all six streaming (overlap) | 12.0–12.5 s | 6.9–8.2 s |
| First token of the new turn (median client) | ~0.94 s | ~1.8 s |

Both engines commit almost the same number of tokens per step. The 55% gap is therefore the per-step cost of six-row verification at 404k context, not draft quality: native acceptance is higher (see below). vLLM's slower first token (1.8 s against 0.9 s) is included in the upstream rate and still does not close the gap.

Output checks: native hashes were identical across all 14 native waves of A1 and A2 (`330a1176 61e41661 206acbcb c9d782ad 5030dfb0 185f7089`). vLLM hashes changed from wave to wave at temperature zero (0 of 6 matched the previous wave), as on 2026-12-04. Its agent-1 output matched native `61e41661` in two waves. All 42 vLLM responses finished by `length` with 768 tokens; preemptions were 0 in every wave.

**vLLM cold coding prime.** The first `--external` attempt (`vllm-B-coding-try1.*`) was the cold wave: 472.5 s in total. vLLM prefilled the six 404k prompts one after another (first tokens at 76, 152, 231, 309, 388 and 466 s, roughly 77 s or 5.2k tok/s each while the earlier streams decoded). Agent 1 therefore finished before agent 4 started, and the tool's `overlap > 0` check rejected the warm-up wave. That was a tool bug: the native path never meets a cold wave 0, because it primes separately. The fix enforces overlap on measured waves only and records it for wave 0 (`tools/long_decode.py`, test `test_serial_cold_warmup_is_recorded_not_rejected`). The arm was then rerun with vLLM's caches warm. Its wave 0 reused 2,424,576 tokens from the device prefix cache, so the 472.5 s cold wave is the vLLM prime figure. The native cold prime is 213–215 s, so native primes **2.2× faster** on this fixture.

Prefix reuse by source (vLLM, per wave): `local_cache_hit` 2,424,576 (all `device`), `local_compute` 381, `external_kv_transfer` 0, in every wave of the rerun. The tool's expected value (2,424,704, block 64) was 128 tokens higher. This is recorded, not enforced, as designed. The cold wave was 2,424,957 `local_compute`. Native reused 2,424,704 per measured wave (RAM tier) and 2,359,296 on wave 0, the first restore after the prime.

## Essay fixture: 6 × ~401k, 800-token essays

| Wave | Native A1 | vLLM B | Native A2 | Native D (released drafter) |
|---|---:|---:|---:|---:|
| 0 | 176.9 | 113.0 | 160.5 | 169.6 |
| 1 | 163.0 | 171.0 | 172.0 | 190.1 |
| 2 | 186.0 | 177.9 | 171.4 | 182.9 |
| **Median** | **176.9** | **171.0** | **171.4** | **182.9** |
| Mean | 175.3 | 154.0 (174.5 without wave 0) | 168.0 | 180.9 |
| Prime | 211.7 s | 447.2 s | 210.7 s | 211.5 s |
| Min free MiB GPU 1 / 2 | 116 / 708 | 1,138 / 1,140 | 210 / 774 | 516 / 670 |

There was **no essay gap** this session. vLLM's later waves (171.0, 177.9) sit inside the native range (160.5 to 190.1); the harness README notes that vLLM compiles kernels on its first long-context wave, which explains the 113.0. Earlier sessions measured vLLM 188–207 against native 166–200, and both engines vary by ±8% from wave to wave. A three-wave sample cannot resolve a gap below about 10%.

vLLM's essay prime took 447.2 s on a fresh LMCache tier, against 190 s recorded on 2026-12-04 and 2026-12-01. Those earlier runs may have restored from the persistent default tier. The prime figure on a fresh tier is this one.

Two vLLM essays stopped early (4,781 and 4,782 of 4,800 tokens in waves 0 and 1); the rate counts actual tokens. Native essay outputs are not bit-stable across boots: A2 matched A1 for 4 to 5 of 6 clients per wave, and D for 4 of 6 (the primes matched 6 of 6). The coding hashes did not have this problem, and the drafter choice adds no divergence beyond boot-to-boot variation.

## Draft acceptance

| Arm | Drafter | Tokens accepted per round | Acceptance of proposed |
|---|---|---:|---:|
| Native A1 / A2 coding | code (k=7), learned | 4.12 / 4.12 | 0.807 / 0.806 |
| | prompt/output lookup | 11.7 / 11.9 (85 rounds) | 0.51 |
| vLLM coding | DSpark k=5 | 3.78 per draft (rerun; 3.83 cold wave) | 0.757 |
| Native A1 / A2 essay | code, learned | 0.81 / 0.80 | 0.707 / 0.705 |
| **Native D essay** | **released (k=5), learned** | **0.82** | **0.715** |
| vLLM essay | DSpark k=5 | 1.32 per draft | 0.264 |

Native figures are totals of the server log's `speculative source=… rounds proposed accepted` lines (prime requests included). vLLM figures are `/metrics` deltas (`spec_decode_num_{drafts,draft_tokens,accepted_tokens}`).

- **Coding:** native lands more per step (4.1 learned plus lookup) than vLLM (3.8). Acceptance is not why vLLM is faster.
- **Essays:** with the production gate (`DS4_CONFIDENCE_THRESHOLD=0.4`), both native drafters propose about 1.15 tokens per round on prose and land 0.80 to 0.82. Loading the released weights changed accepted tokens per round by +0.01 to +0.02. The D arm's +5% median (182.9 against 171.4 to 176.9) is within wave noise and does not come from acceptance. vLLM always drafts 5 tokens and lands 1.32 per step on prose. The remaining acceptance difference on prose is therefore the gate, not the weights. To separate the two, the released drafter would need to run without the confidence gate (`DS4_CONFIDENCE_THRESHOLD=0`, k=5). That arm was not run.

## Expert misses and uploads

The production image exposes no expert miss or upload counters. Native `/metrics` (`*.metrics.jsonl`, `*.metrics-final.json`) has scheduler, prefix and swap fields only, and the server log has only prefill, prefix-tier and speculative lines. The `acq_miss_sum` phase split and `DS4_DECODE_PHASE_WINDOW` from the graph design note exist only on the unmerged branch. To keep production settings, `DS4_PREFILL_TIMING` was not enabled.

## Faults and core dumps

There was no fault in this session: 5 native boots, 2 cold coding primes and 3 cold essay primes, all with core dumps enabled. The kernel Xid count stayed at 11 throughout. No `error 700`, no `terminating worker`, and no `core.*` in any prefix tier (`*.prefixls`, `cores_copied=0`). The coding prime has now faulted in 2 of 14 cold primes. The earlier A1 fault artifacts (`native-coding-A1.*`, 00:40 to 00:43) are kept unchanged.

## Caveats and non-comparable items

- The two engines produce different text. vLLM output hashes change from wave to wave at temperature zero, so throughput is compared on identical prompts and output lengths, not identical outputs. All responses in both engines were 768-token `length` finishes on the coding fixture.
- The tool's review listed these external-mode differences, all accepted here: prompt size is checked through vLLM `/tokenize` digests instead of native `count_tokens`; expected reuse is block-64 arithmetic and is recorded, not enforced; native `--sample-steady` has no external equivalent; vLLM's `/metrics` is scraped with a short settle loop after each wave.
- vLLM's cold wave 0 serialised the six prefills, so its prime and its warm-up decode cannot be compared with the native prime and wave 0. Compare only measured waves.
- vLLM ran with its recipe defaults: CPU decode experts on, `--max-num-seqs 6`, a fp8 KV pool of 2.77M tokens, and DSpark k=5. Its free VRAM is static (about 1.14 GiB). Native minima went down to 116 MiB on the essay fixture (A1, GPU 1), with no OOM or retry message.
- The vLLM coding rerun was warm (device prefix cache) from wave 0 on. The native wave 0 was also warm (RAM-tier restore).
- Three essay waves per arm, as requested. The ≥3 rule is met but cannot resolve differences under about 10%.
- The D arm kept prompt/output lookup and the confidence gate, so it is not the full `reference-drafter.yml` profile.

## Decision

1. **Native does not lead on the 404k coding fixture. vLLM leads by 55% (upstream) or 48% (whole wave).** At 25k native leads by 17% (Round 67 bracket). This is now the largest measured gap, and it is on the production workload. Items 3 and 4 (full-step decode graphs, then two-home decode on graphs) are **required**, not optional. Their target is the native step time at six rows × 404k context (about 100 ms against vLLM's 66 ms at equal tokens per step).
2. **The released drafter recovers none of the essay result through acceptance** (+0.01 to 0.02 tokens per round). There was no essay gap this session to recover. Item 5 (session-aware drafter policy) **drops in priority**: acceptance is not the gap on coding (native leads it), and on prose the gate, not the weights, limits proposals.
3. Next measurement before building: profile the native six-client 404k coding decode step (phase split per layer, nsys `profile.sh` on this fixture) to locate the extra ~34 ms per step. Candidate sources: attention and indexer at 404k on the owner only, owner/peer alternation, launch and host time, and expert misses (no counter is available on `latest`).

Production (`latest`, `dc75087`) is unchanged.

## Receipts

[`results/agents/vllm-gap-coding-20261205/`](../results/agents/vllm-gap-coding-20261205/):

- Scripts and settings: `arm.sh`, `summarize.py`, `core-compose.yml`, `vllm-lmcache-fresh.yml`, `histories.json` (A1), `histories-A2.json`.
- Per arm (`native-A1-coding`, `native-A1-essay`, `vllm-B-coding`, `vllm-B-coding-try1`, `vllm-B-essay`, `native-A2-coding`, `native-A2-essay`, `native-D-released-essay`): `.meta` (power limits, env check, Xid before and after), `.jsonl`, `.err`, `.vram`.
- Native arms also have `.prime.jsonl`, `.server.log`, `.metrics.jsonl`, `.metrics-final.json` and `.prefixls`; vLLM arms have `.prom-before` and `.prom-after`.
- vLLM session: `vllm-B.meta`, `vllm-B.server.log`, `vllm-B.warmup.json`. `summary.log` has the essay lines.
- The first attempt's fault artifacts (`native-coding-A1.*`, `run-arm.sh`) are unchanged.
