# Round 46 concurrent cold prefixes

**Keep round 43 as the latest checkpoint.** Ordinary concurrent edits produced zero matching pending rows across 31 model requests. Attaching the same repository reference to every agent produced 98,304 matching rows across 24 requests. That warrants a targeted trial if shared-reference launches recur in the deployment. The next general-purpose experiment will measure how long a streaming client waits when independent cold prompts arrive.

## Complete Pi edits

Each cohort launched three Pi 1.4.0 processes together in separate Go worktrees with prepared build caches. All three used the same session marker within their cohort. The second cohort attached the same 176,645 bytes of pinned repository source and documentation to each task. After launch, Pi controlled its own reads, edits, test commands and subsequent inference requests. All six sessions completed the inspect, failing test, edit, passing test sequence and passed the held-out grader. Each cohort ran once, on the observer build. [Task and counters per cohort](../results/agents/round46-prefix-overlap.json)

| Three concurrent edits | Model requests | Input tokens across turns | Already restored | Rows requiring prefill | Requests with a pending match | Additional matching rows |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 31 | 213,172 | 24,576 | 188,596 | 0 | 0 |
| Same repository attachment | 24 | 1,424,428 | 1,093,632 | 330,796 | 2 | 98,304 |

In the shared-reference cohort, potentially shareable rows accounted for **29.7% of the work still requiring prefill**, or **6.9% of all input tokens**. Neither figure estimates a throughput or latency improvement. The ordinary sample covers three distinct tasks. The frequency of shared-reference launches in normal service remains unknown.

## Paired replay on round 43

Three Pi coding tasks fixed a flag parser, a self-update check and a model-variant editor. We replayed their captured first requests with an eight-token output budget on two fresh boots. One used the round 43 release and the other added an admission counter to the same inference configuration. Each boot had its own empty prefix tier on host GPUs 1 and 2. The first three requests in a wave launched within 1 ms of one another. The one-request prime used a shortened input. [Captured workload and reproduction](../pi-edit/README.md#concurrent-cold-prefixes)

| Replay wave | Input tokens | Already restored | Entrants with pending matches | Additional matching rows |
|---|---:|---:|---:|---:|
| Ordinary tasks, no reference | 4,867 | 0 | 0/3 | 0 |
| Shared reference, original distinct session IDs | 163,988 | 0 | 0/3 | 0 |
| Shared reference, common system prompt | 163,948 | 0 | 2/3 | 98,304 |
| Repeat of the shared wave | 163,948 | 163,840 | 0/3 | 0 |
| Shortened single request to prime a fresh prefix | 28,705 | 0 | 0/1 | 0 |
| Full inputs after the shorter prime | 163,963 | 73,728 | 2/3 | 49,152 |

With the common system prompt, two requests could each match the earlier request at 49,152 tokens. After the shorter prime, all three had already restored 24,576 tokens, leaving 24,576 additional matching rows for each of the two followers. On the fully warm repeat, just 108 rows across the three requests required prefill. All 16 responses matched across the two boots on visible text, reasoning, tool calls, prompt and completion usage, and finish reason. [Per-request receipts](../results/agents/round46-prefix-overlap.json)

The counter compares exact token prefixes at checkpoint positions still pending in both the new request and an earlier resident prefill. It takes the largest match once per entrant and deducts whatever the entrant already restored. All observed target matches also had a donor configured to use the drafter. A complete draft sidecar, publication before eviction, and a follower willing to wait would still be needed to realize that reuse. The experiment measures potential duplicate work. It leaves the scheduler’s execution policy intact. [Counter definition](../../docs/engine.md)

## What the proxy history can establish

The query counted successful requests from Pi, OMP, Claude CLI and Codex Exec that used the selected DeepSeek Flash aliases from November 9, 2026, through December 3 at 00:30 UTC (exclusive). A long request has more than 12,288 prompt tokens. The overlap window includes queueing, prefill and streaming. Each column counts an arrival once even if several prior requests are open. [Reproducible aggregate query](../harness/analysis/prefix_arrivals.sql)

| Route and admission date | Calls | Long calls | Arrived during a prior call | Long call arriving during a prior long call |
|---|---:|---:|---:|---:|
| Earlier Flash aliases, before November 24 | 65,047 | 63,590 | 50,359 | 48,750 |
| Later Flash aliases, from November 24 | 194 | 114 | 4 | 2 |
| Explicitly named Rust routes, full interval | 0 | 0 | 0 | 0 |

Of 67,844 agent-tagged records including failures, zero contained stored messages or proxy request bodies. The history has no native admission or restoration counters. It cannot establish whether overlapping calls had matching cold prefixes or whether those alias requests reached this engine. Direct calls bypass the proxy. The two live cohorts provide a separate native measurement on known inputs.

## Reboot and service verification

The routine host reboot interrupted the first control before it recorded any waves. At boot the temporary and production containers both tried to reserve the inference GPUs and hit CUDA out-of-memory errors. We stopped the temporary container and set the benchmark overlay’s restart policy to `no`. We then ran both arms from scratch with exclusive access to the inference GPUs. Both completed with zero container restarts, and the kernel logged zero NVIDIA Xids during the comparison and restoration. The original round 43 container returned to healthy service. The native endpoint and the LiteLLM OpenAI route each returned the requested digit, and native metrics confirmed the observer was off. [Images and service checks](../results/agents/round46-prefix-overlap.json)
