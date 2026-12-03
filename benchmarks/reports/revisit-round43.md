# Which experiments are worth revisiting after round 43?

Round 45 measured real Pi tool delays and replayed three clean-build tasks with a larger idle-prefill cap. Two had eligible long turns, and one served as a below-threshold control. [Tool-return results](idle-prefill-round45.md)

Round 44 tested the first recommendation on both inference GPUs. A production control finished the full 401k workload faster than either candidate. [Hardware results and decision](expert-placement-round44.md)

**Test a smaller change to expert placement first.** The archive contains an actual throughput gain, a repeatable coding cost in the original three measured waves, and enough routing data to choose a less disruptive candidate. A second opportunity is to measure how often real tool calls leave time for idle prefill above the current length cap. This investigation used archived runs and an offline replay. The live round 43 checkpoint stayed in service.

## Static expert placement

The earlier plan gave coding and technical essays equal weight when choosing which experts to pin in VRAM. Six clients generating essays on fresh 401k contexts delivered 204.5 and 203.0 tok/s, about 4% above the two earlier control runs. Priming took 201.77 s against 198.74 and 198.81 s. Those files omit elapsed time for the decode waves, so the net client-time gain is unknown. The essay fitting run used the same synthetic prompt generator and topics as the benchmark. The later mixed-workload run also had a harness override that enabled async peer prefill and recorded a GPU fault. That run cannot attribute the fault to placement. [Historical GPU runs](../results/decode/expert-placement-replay-20261202.json) · [Original ledger](../experiment-ledger.md)

On six 25k coding edits the mixed plan averaged **524.8 vs 555.2 tok/s** across three measured waves using the historical `shared_tok_s` metric. Whole-wave throughput also fell, from 552.4 to 522.4 tok/s. Matching by prompt within each wave recovered identical content hashes, reasoning hashes and token counts on all 18 requests. Placement shifted which experts were permanently resident. The coding and essay routing counts suggest why the effect differed by workload. The historical comparison ran in fixed order and also moved 13 pinned slots between GPUs. It did not isolate the cost of individual misses. [Original timings and output hashes](../results/decode/expert-placement-replay-20261202.json)

### What the routing counts show

Each number is the percentage of measured routes or dispatch references assigned to an expert outside the permanently resident set. A lower number means fewer accesses depend on the dynamic expert cache. An access to this set can still hit in VRAM.

| Plan | Cold experts replaced | Coding decode routes | Essay decode routes | Coding prompt routes | Essay-run prompt routes | Separate 404k coding dispatch references |
|---|---:|---:|---:|---:|---:|---:|
| Production | 0 | 0.17% | 25.29% | 0.54% | 1.29% | 17.03% |
| Normalized coding only | 70 | 0.16% | 24.97% | 0.89% | 1.81% | 16.88% |
| **2% essay weight** | **448** | **0.24%** | **6.92%** | **1.34%** | **2.35%** | **15.95%** |
| 10% essay weight | 862 | 0.39% | 3.48% | 2.04% | 3.19% | 15.42% |
| Historical 50% essay weight | 1,455 | 0.96% | 1.60% | 2.86% | 3.88% | 15.88% |

The 2% candidate captures **78% of the historical plan’s reduction in essay decode routes to cold experts** while moving fewer than a third as many placements. Both prompt columns worsen, which makes cold priming a deciding measurement. The separate 404k coding trace favors even the historical 50% plan despite that plan’s measured short-coding regression. The trace can screen candidates but cannot predict throughput on different coding tasks. [Full counts, 5% and 25% alternatives, and frozen 2% plan](../results/decode/expert-placement-replay-20261202.json)

**Replay method.** The two original input files contributed 26,886,690 coding and 3,653,100 essay decode routings across 40 backbone layers and 384 experts per layer. The production plan ranks raw counts by `50 × decode + prompt`. The mixed-plan method divides each workload’s prompt and decode histograms by their respective totals, blends coding and essay shares at the stated weight, then gives decode a weight of 50 and prompt a weight of one. The weight describes the scoring formula. The actual production traffic mix is unknown. Both checked-in plans were reproduced exactly by ranking the lowest 4,900 scores across the two GPUs. The intermediate plans select the lowest scores per GPU to preserve production’s 2,461 and 2,439 cold slots. Score ties use layer then expert ID. The normalized coding-only row shows the effect of changing the scoring method even at zero essay weight. [Plan builder](../../tools/make_plan.py) · [Startup placement](../../src/moe.rs)

The final column comes from a separate November 26 capture of six 404k coding continuations repeated over six measured waves. It counts 2,512,762 backbone expert acquisitions across both GPUs, one per expert in a physical dispatch group. We excluded the warm-up and drafter layers and verified both trace hashes and the original group, access and miss totals. The fitting histograms count token routes. The separate trace informed candidate selection, so fresh workloads are still needed for validation. [Trace provenance](expert-cache.md#expert-traffic-and-replay) · [Archived histograms and checksums](../results/decode/expert-placement-replay-20261202.json)

**Deciding test.** Compare production, the frozen 2% plan and the normalized coding-only control on the round 43 image. Hold headroom at 1 GiB and async peer and async scratch off. Bracket each candidate with production, use equally fresh prefix tiers, and match prompts across arms. Include different coding repositories and essay topics from the fitting data. Time the six-client edits, cold prime, repeated 401k waves and first edit after the essays. Record complete client wall time, the output and reasoning hashes, and expert uploads per device in a separate diagnostic run. Advance only if the essay improvement survives priming and coding stays inside the paired control spread, with matching outputs and a clean release gate. [Decode harness](../harness/decode.sh) · [Long-context harness](../harness/long_ctx.sh) · [Release gate](../harness/gate.sh)

The candidate for the GPU comparison can be reproduced from the engine checkout by extracting the saved assignments.

```sh
jq '{cold: .plans.two_pct_essay.cold}' benchmarks/results/decode/expert-placement-replay-20261202.json > /tmp/cold-2pct.json
```

## Tool-return latency

Directly reusing KV produced during generation cut the first event after a tool result from 4.60 s to 0.34 s. The next greedy response changed from 62 to 59 tokens and a later turn issued a different shell command. The serving profile already uses canonical prefill during idle time. On the captured Go fix this gave 0.097 s versus about 4.17 s after a six-second tool delay, 2.67 s versus about 4.2 s after a two-second delay, and essentially equal latency on immediate return. All 54 responses matched. Those are historical, single-client timings on a 6,883-token producer history. [Tool-return measurements](tool-return.md) · [Raw replays](../results/agents/pi-tool-return.json)

Across 12 Pi launches of that same task, 85 completed tool-producing turns had a subsequent request. Of the 29 that also generated at least 512 tokens, one exceeded the production cap of 32,768 tokens. It reached 43,000 tokens. The subsequent stream was incomplete and the per-request timestamps omit the actual idle gap. This sample gives too little evidence for raising the cap. Capture the previous stream end and next request start on one clock across independent tasks. If long turns regularly have idle time, compare the current cap with a higher one on 40k–100k tool histories. Check exact tool calls, full task completion and other clients’ p95 time to first output. [Pi launch receipts](../results/agents/agentic-coding-pi.json) · [Capture timestamps](../pi-edit/trial.py) · [Current eligibility check](../../src/model.rs)

## Async scratch

Both fixed scratch modes passed the round 43 release gate. Always-async reached 224.5–229.0 tok/s in the last four long waves, but the whole 101k-plus-401k sequence took 481.3 s versus 467.1 s with plain scratch. Both attempts to switch modes inside one process faulted on the first short edit after the warm 401k waves. Even the version that drained both devices saved only 11.45 s across six warm waves and spent an extra 13.98 s on the prime. The faulting allocation remains unidentified. Keep plain scratch for mixed service. A dedicated long-lived warm workload could justify timing fixed always-async from startup through enough consecutive waves to find its break-even point. [Fixed-mode A/B](../results/decode/round43-allocator.json) · [Release gates](../results/decode/round43-release.json) · [Phase-switch results](../results/decode/round43-hybrid.json)

## Experiments to leave closed

| Experiment | Why the original result does not justify more work |
|---|---|
| Locking the 103 GiB Engram tables in RAM | It improved 16k prefill after decode but slowed fresh requests and reduced available RAM from 233 to 128 GiB. The shipped host page policy already addresses that workload. In its own three paired runs, 16k after decode fell from 12.3 to 4.9 s and the full sequence from 76.5 to 56.6 s. [Page-policy measurements](../experiment-ledger.md#host-page-policy-and-shard-share-under-shard-from-full-2026-11-29) |
| DSpark Markov shortlist | Its kernel dropped from 96.6 to 28.5 µs. At 404k the engine needed 637 verification rounds versus 602 and delivered 4.2% fewer tokens per second. Reopen only if a new proposal can preserve drafting effectiveness. [Shortlist comparisons](../results/decode/c1-markov.json) |
| Speculative expert prefetch | Lookahead predicted 41.9% of just 0.40 misses per layer. Extra routing, host waits and speculative uploads accompanied lower throughput on both workloads. Six-client coding fell from 556.9 to 508.8 tok/s with identical outputs. Changing static placement tests the same transfer cost without adding work on every layer. [Prefetch measurements](../experiment-ledger.md) |
