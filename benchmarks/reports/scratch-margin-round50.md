# Round 50 plain scratch recovery during late Pi prefills

The round 49 server learned to wait for shared cold prefixes, but a full coding cohort crossed the 256 MiB free-memory guard during subsequent turns. Its plain allocator sought 64 MiB beyond a failed scratch request. This comparison tests a 512 MiB recovery margin with the same 4 GiB expert-cache headroom, 10-second prefix wait, stream-ordered expert slots and plain scratch on both 600 W inference GPUs. The additional 448 MiB raises the requested physical recovery target. The test measures whether the subsequent allocation actually leaves that space free. Initial successful allocations still follow the production allocate-first path. [Round 49](native-prefix-wait-round49.md)

## Captured workloads

Two independent Pi runs used the round 49 image and fresh private prefix tiers. The forwarding client saved the exact HTTP body and a monotonic presend timestamp for each request. It also saved the streamed response privately, with a completion marker after the stream finished. The measured timestamp precedes the upstream call. The later shared-reference capture used an additional timestamp immediately before opening that call. Raw requests, responses and tool content are in the local private benchmark archive. The results ledger contains fingerprints and timings.

| Capture | Model requests admitted | Confirmed complete responses | Outcome |
|---|---:|---:|---|
| Ordinary edits | 21 | 19 | GPU 1 reached 86 MiB free, GPU 2 had 4,110 MiB. Two requests were still in flight at the guard stop. |
| Shared repository reference | 24 | 24 | All three tasks passed their held-out tests and workflow checks. The cohort took 178.32 s. Sampled minima were 728 and 3,364 MiB. |

The source logged two plain scratch physical recovery retries for ordinary edits and four for the shared-reference cohort. The engine admitted every captured request. Both workers recorded zero restarts and zero Xids. The original production container passed native and LiteLLM smoke checks after both runs. The ordinary fixture includes the two terminal request bodies. They were turn 4 of the flag-parser task and turn 10 of the variant-editor task. Their partial response files carry no verified output or completion time. The private fixtures and runner logs are archived under `~/.cache/ds4-flash-rs/profiles/round50-scratch-recovery-20261202` on the benchmark host. [Capture and replay procedure](../pi-edit/README.md)

## Recovery and instrumentation

The experimental margin applies to a new plain scratch allocation after CUDA reports allocation exhaustion. It covers the optimistic reservation retry and the subsequent synchronized physical recovery if needed. The default is 64 MiB. In diagnostic mode the engine records real buffer capacity, physical free bytes, idle scratch and resident and evictable expert slots around each recovery and retry. It also records initial attempts for new plain buffers of at least 256 MiB. The trace samples CUDA free memory from a separate host thread so diagnostics do not consume an allocation error on the worker thread. The extra queries can change timing. Every frozen-replay arm enables the same trace. The trace identifies the local CUDA device. Local device 0 is host GPU 1. [Allocator](../../src/runtime.rs) · [Expert cache](../../src/moe.rs)

The experiment exposed an error-handling issue in the post-OOM reservation path. Failure to remove a chosen expert slot now stops the retry and propagates the error. Running out of eligible victims still permits the normal retry. The release-feature host suite passed 123 tests, with 54 hardware or model tests ignored in that invocation. The production checkpoint remains at round 43.

## Fixed-arrival comparisons

Each workload has its own fresh before / wider / after boots. The three arms use the same engine binary, trace settings and 256 MiB watchdog. Each request is replayed with its original body bytes and offset from the first recorded presend. The schedule is open-loop: a client can submit a frozen later turn while the server is still finishing the preceding turn for that task. The receipts record that overlap and the actual dispatch lag. The agent and its tools are not rerun during replay. The reviewed strict parser independently reproduced all 43 completed source fingerprints. All ordinary arms used a pinned copy of the replay reader from `5408cba` (one unused import differed) and kept parsed output fingerprints. Their raw replay SSE framing cannot be rechecked. The shared-reference arms use the reviewed reader from `bc05ec9`, which validates complete event framing and final usage. The ordinary replay lets the two requests still active at the source guard finish, so its full elapsed time extends beyond the source capture.

| Ordinary fixture, host GPU 1 | Before, 64 MiB | Wider, 512 MiB | After, 64 MiB |
|---|---:|---:|---:|
| Lowest free MiB after a traced successful initial allocation | 13.25 | 111.25 | 51.25 |
| Lowest free MiB after successful optimistic reservation retry | 125.25 | 497.25 | 191.25 |
| Lowest free MiB after successful synchronized physical retry | 87.25 | 533.25 | 71.25 |
| Successful initial allocations leaving under 256 MiB | 4 | 6 | 4 |
| Successful retries leaving under 256 MiB | 6 | 0 | 4 |
| Lowest free MiB at external watchdog samples | 2,242 | 1,184 | 2,144 |
| Elapsed to last completed request, seconds | 186.48 | 181.38 | 183.84 |

All three ordinary arms admitted and completed all 21 requests. All 19 comparable responses matched the original in finish reason, usage, visible text, reasoning and tool actions. The two remaining responses also matched across all three replay arms. The arms respectively recorded one, three and zero submissions while the same task’s prior turn was outstanding. None triggered the external watchdog. The original 86 MiB guard stop identifies the source of this fixture. The internal trace reproduced low physical headroom across the bracket even though the slower external sampler missed each dip.

On the wider arm, the lowest observed free memory followed a successful 896 MiB initial allocation. GPU 1 went from 1,007.25 MiB physically free to 111.25 MiB. The engine recorded 1,115 MiB in idle scratch buffers and 10,934 MiB of evictable expert storage at that call. The allocator tried the new allocation first, it succeeded, and the OOM recovery path never ran. The two 64 MiB controls also reached their lowest initial-allocation reading on an 896 MiB buffer.

| Shared-reference fixture, host GPU 1 | Before, 64 MiB | Wider, 512 MiB | After, 64 MiB |
|---|---:|---:|---:|
| Lowest free MiB after a traced successful initial allocation | 81.25 | 17.25 | 67.25 |
| Lowest free MiB after successful optimistic reservation retry | 85.25 | 319.25 | 73.25 |
| Lowest free MiB after successful synchronized physical retry | 65.25 | 521.25 | 85.25 |
| Successful initial allocations leaving under 256 MiB | 4 | 9 | 5 |
| Successful retries leaving under 256 MiB | 8 | 0 | 9 |
| Lowest free MiB at external watchdog samples | 2,954 | 4,080 | 4,026 |
| Elapsed to last completed request, seconds | 177.25 | 177.23 | 177.22 |

All three shared-reference arms matched all 24 original responses. In each arm two followers waited through donor completion. There were four, five and three overlapping same-task turns respectively, with no same-task dispatch inversions. The last request had a fixed release time about 175 s after the first. The elapsed times describe the replay schedule; they cannot establish the time an autonomous agent would take to finish its edits.

On the wider arm a 1,504 MiB plain scratch allocation succeeded with 1,521.25 MiB physically free on host GPU 1, leaving 17.25 MiB. At that point the engine counted 3,858 MiB in idle scratch and 5,422 MiB of evictable expert storage. The data identifies candidates for reclamation. It does not establish that any single idle buffer was eligible for that allocation.

## Decision

Retain round 43. A 512 MiB target kept every observed successful retry above 256 MiB on both frozen fixtures. It still allowed 15 traced, initially successful allocations on GPU 1 to leave less than 256 MiB across the two wider arms. The comparison covers two margin settings; it does not establish the smallest adequate recovery target. All 135 replay requests completed across six boots, with zero worker restarts and zero Xids. All 129 responses with a complete source baseline matched it, and the three replay arms agreed on all 45 distinct requests. The separate live ordinary capture had one watchdog stop. Both native and LiteLLM smoke tests passed on the restored round 43 container.

The next comparison should check physical capacity before a new large plain scratch allocation would consume the reserve, then reclaim safely retired idle buffers and measure the remaining shortfall before evicting experts. The replay traces can measure whether that policy protects first attempts and how often it costs an extra query or eviction. Full Pi workflows, warm decode and the six-client burst still need to qualify a release candidate. [Per-request receipts, recovery traces and restoration](../results/agents/round50-scratch-recovery.json)
