# Round 45 idle prefill after long coding turns

**Keep the production cap at 32,768 tokens.** Raising it to 65,536 shortened one clean-build tool return from 1.89 and 1.88 s in the controls to 0.68 s. The generated Go edit differed by one comment and both versions passed the tests. Six clients arriving during background prefill saw p95 time to first output rise to 717 ms from 492 and 466 ms in the controls. Round 43 remains the production checkpoint.

## Observed tool gaps

Nine independent Pi 1.4.0 sessions fixed three Go bugs on the live round 43 service. Every session passed its public and held-out tests, completed the inspect/test/edit/test workflow, and supplied a complete timing record for every tool return. The relay matched tool-call IDs, then timed the interval from the previous stream’s final event to the next POST on a single monotonic clock. The median was 102 ms across 69 returns. This includes Pi dispatch and local transport. [Per-turn receipts and graded outcomes](../results/agents/round45-tool-gaps.json)

| Three sessions per condition | Matched returns | At least 512 generated KV tokens | Also above 32,768 history tokens | Also more than 200 ms before return |
|---|---:|---:|---:|---:|
| Ordinary starting context, prepared Go cache | 27 | 14 | 3 | 1 |
| Repository reference attached, prepared Go cache | 21 | 7 | 7 | 0 |
| Repository reference attached, initially empty Go cache | 21 | 8 | 8 | 2 |

The ordinary flag-parser session grew from 1,649 input tokens to a 39,464-token tool-producing history. Its one qualifying return above the cap took 223 ms, leaving an estimated 23 ms after the engine’s 200 ms grace period. The six long-context sessions started near 54.6k tokens because the benchmark supplied a fixed 176,645-byte reference of pinned source and documentation. The frequency of such histories in ordinary production traffic remains unmeasured.

With an empty Go build cache, the self-update task returned from its first test after 4.303 s. Its producer had 59,575 committed tokens, including 1,197 generated during that turn. The flag-parser test returned after 4.255 s at 65,186 committed tokens, including 9,620 generated. The model-variant fixture also ran tests for 4.246 s, but its producer generated only 200 KV tokens. Both tested caps retain the 512-token minimum. Each sandbox reused its build cache for subsequent commands. [Timing harness](../pi-edit/tool_gaps.py) · [Tests and reproduction](../pi-edit/README.md)

## Controlled cap comparison

The same release image ran three fresh boots with caps of 32,768, 65,536 and 32,768 tokens, in that order. Each boot used an empty private prefix tier, the production 6 GiB RAM prefix cache, 1 GiB MoE headroom per GPU and the same two RTX PRO 6000 GPUs at 600 W each. Each replayed the complete recorded conversations for the three clean-build tasks, keeping request bodies, history and tool-result timing fixed. Tools had already executed during the live sessions. First-event latency runs from submitting the tool result to receiving the first reasoning, visible text or tool-call delta. [Frozen-request client](../pi-edit/replay_gaps.py) · [Raw per-arm timings, prefix reuse and parity](../results/agents/round45-cap-replay.json)

| Tool result and producer history | 32,768 before | 65,536 | 32,768 after |
|---|---:|---:|---:|
| Self-update, 59,575 tokens | 1.233 s | 1.222 s | 1.227 s |
| Flag parser, 65,186 tokens | 1.886 s | 0.676 s | 1.876 s |
| Model variant, 57,575 tokens and 200 generated | 1.095 s | 1.110 s | 1.073 s |

The two production controls restored 49,152 tokens for all three test results. At the higher cap the flag-parser result restored 61,440 tokens. The self-update result still restored 49,152 after the idle counter advanced by 10,368. The model-variant producer stayed below the generation threshold. Each table cell is one tool return on one fresh boot.

**Why the two long builds behaved differently.** For self-update, the idle worker advanced from 49,152 to 59,520. The 59,678-token consumer looked up 12,288, 24,576, 49,152 and 59,648. None of its lookup positions fell on one of the newly prepared boundaries. For the flag parser, the idle schedule and the 65,314-token consumer’s lookup both included 61,440. A cache lookup at that position succeeded. The idle counter measures computation. The worker publishes a completed snapshot on a subsequent scheduler step. [Foreground and idle checkpoint schedules](../../src/model.rs) · [Prefix lookup](../../src/prefix.rs)

The faster flag-parser return used 937 completion tokens and issued a single `write` in every arm. A fourth boot reproduced the higher-cap write and the three responses leading up to it. Both versions wrote the same file with identical executable Go code. One comment changed from “environment-variable references” to “environment-variable expansion.” We applied each write independently, ran `gofmt`, and ran the public and held-out tests. Both passed. Subsequent frozen requests used the original tool history, so this grades the edit itself. A new end-to-end Pi run could take a different path. [Exact write diff, digests and grader results](../results/agents/round45-cap-replay.json)

## Six other clients arriving during idle prefill

In a separate replay we replaced three ordinarily short tool intervals with 4.303 s pauses. Six unrelated one-token requests arrived 450 ms into each pause. The frozen consumer ran on an independent deadline. Each table cell gives the median and maximum time to first output.

| Six-client wave after producer turn | 32,768 before | 65,536 | 32,768 after |
|---|---:|---:|---:|
| 4 | 491 / 492 ms | 716 / 717 ms | 454 / 456 ms |
| 5 | 416 / 417 ms | 462 / 463 ms | 444 / 446 ms |
| 7 | 445 / 446 ms | 512 / 513 ms | 464 / 466 ms |

All 18 probes in each boot returned the requested digit. The nearest-rank p95 over 18 requests in each boot was 492, 717 and 466 ms. With 18 samples, that p95 is the largest observation. The requests came from three correlated waves. At the higher cap the idle counter advanced by 1,536, 512 and 512 rows across those windows. The production controls recorded zero idle rows on all three. The maximum deviation from a scheduled probe arrival was 2.2 ms. The largest consumer timing deviation across all four replays and all three boots was 0.2 ms.

The two control boots matched on all 35 frozen outputs. The benchmark captured reasoning, visible text, canonical tool arguments, token usage and finish status. All boots completed without a container restart or GPU fault. The higher cap changed four of the eight flag-parser replies, including a later shell call and the final visible answer. The other three conversations and all short probes matched across arms. The restored production server uses the original cap and image. The native endpoint and LiteLLM each passed the final smoke test.

## Reproduction

Use the Pi benchmark instructions to generate new task sessions or replay the original four captures on this workstation. Each private workload directory under `~/.cache/ds4-flash-rs/profiles/round45-tool-gaps-20261202/` contains its `trial.json` and `requests/`. The three clean-build workloads use the measured intervals. The fourth workload, `variant-long`, uses the six-client foreground schedule. Set `DS4_IDLE_TOOL_PREFILL_MAX_TOKENS` separately for each fresh server. [Reproduction commands](../pi-edit/README.md)
