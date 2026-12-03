# Round 49 native admission for shared cold prefixes

Round 47 measured what happened when a client already knew which requests shared an attachment. Round 49 gives the scheduler the original requests at the same time and asks it to discover the opportunity itself. The three coding tasks come from captured Pi first turns. The shared fixture normalizes a system session marker so the rendered token sequences have a common prefix. The distinct fixture retains the original per-session markers. All ten standard waves use the captures’ original four tools and 64,000-token output budget. [Capture preparation](../pi-edit/prefix_overlap.py) · [Native benchmark and comparison procedure](../pi-edit/README.md#native-scheduler-prefix-wait-bracket-round-49)

## Admission policy under test

With the default `DS4_PREFIX_WAIT_MS=0`, the scheduler admits requests normally. In the enabled arm the policy looks for a unique ready prefill that can publish a compatible target checkpoint and, when needed, its draft window. It checks actual token IDs, canonical checkpoint positions, configured tier capacity, and whether an existing cached position already covers the match. A follower needs at least 8,192 additional reusable rows. A donor qualifies if it offers tools or requests at most 512 output tokens. An unrelated decoder prevents a new hold.

Followers wait outside the resident GPU slots and can be deferred once. Other ready jobs can pass them. The completion path releases followers for ordinary cache lookup. A disconnected or stalled donor, suspension, an unrelated decoder, or expiry also releases them. The 10-second trial deadline is checked at scheduler decisions, so a running model step can extend the observed wait. The metrics count release reasons, actual time held and candidate rows. The benchmark separately checks the rows actually restored. [Scheduler](../../src/api/scheduler.rs) · [Checkpoint eligibility](../../src/model.rs) · [Cache lookup](../../src/prefix.rs)

The two immediate controls and the enabled arm use the same binary, 4 GiB expert headroom and fresh private caches. The overlap observer is on for all three. Alongside the ordinary, distinct, shared, warm, priming and partial-restore waves, the three stress cases cover a long prose donor without tools, a separate active decoder, and cancellation of a known donor. All proposed tool calls are recorded as hashes without executing them. The comparison checks request identities, finish reasons, token counts, reasoning, visible responses and canonical tool actions.

## Native three-client comparison at 4 GiB

Each column represents a fresh boot on the same image. Times are seconds from the start of the wave. The first-output row measures the median client in each cohort. Shared cold and warm figures are medians of three waves. The remaining timings each cover a single wave per boot.

| Workload | Immediate before | Native wait | Immediate after |
|---|---:|---:|---:|
| Cold shared, whole wave | 16.145 | 8.293 | 16.246 |
| Cold shared, first output | 14.752 | 7.280 | 14.874 |
| Partially cached, whole wave | 9.645 | 5.902 | 9.724 |
| Already warm, whole wave | 1.370 | 1.360 | 1.364 |
| Already warm, first output | 0.199 | 0.214 | 0.196 |
| Ordinary edits | 2.349 | 2.366 | 2.351 |
| Distinct session markers | 16.451 | 16.501 | 16.489 |
| Long prose donor | 19.473 | 19.607 | 18.900 |
| Unrelated active decoder | 52.814 | 51.802 | 51.786 |
| Cancelled donor and two remaining clients | 13.179 | 11.111 | 13.101 |

Both followers restored an additional 49,152 rows in each cold wave and 24,576 each in the partially cached wave. Their mean hold time ranged from 4.57 to 4.66 s cold and was 2.57 s for the partial restore. The donors completed before the deadline. When the client deliberately cancelled its donor, both live holds released, both followers finished, and together they restored 24,576 rows from progress already published. Long prose, active decode, ordinary, distinct and warm inputs incurred zero holds. Small timing differences remain in these controls. In particular, the enabled boot added 15–18 ms to median warm first output. The long-prose follower finished in 10.36 / 10.36 / 10.39 s across the three arms.

All 114 persisted target and draft files matched byte-for-byte across the three boots, including all 80 standard files from round 48. All 13 waves on every boot passed the protocol checks. All 36 completed requests per boot matched in usage, finish reason, reasoning, visible answer and canonical tool actions, plus the one planned cancellation. The worker stayed up with zero restarts and the kernel journal recorded zero Xids on all three boots. Each arm recovered one 1,536 MiB scratch allocation on the unrelated-decode wave. Plain-mode recovery logs the physical free-memory target, which includes a 64 MiB margin and was 1,600 MiB here. The retry evicted 35 / 80 / 134 slots. Minimum sampled free GPU memory across the pair was 942 / 3,984 / 1,136 MiB. [Request receipts, metrics and snapshot comparison](../results/agents/round49-native-prefix-wait.json)

The production-feature Rust suite passed 118 host tests, with 54 hardware or model tests ignored in that invocation. The five new benchmark-client tests passed. A separate build without the production recipe features failed to link six recipe functions on both the pre-repair revision and the candidate.

## Complete Pi coding sessions

Three Pi agents worked in independent Go checkouts on the flag parser, self-update check and model-variant editor. They chose their own tools and next requests. Each boot ran ordinary edits first, followed by the same edits with a common repository attachment. The driver recorded first-request hashes, per-turn timings, usage, patch and tree hashes, and the held-out grader results. The workflow check also required the agent to inspect the source and demonstrate a failing test followed by a passing test. Group wall time includes setup and grading. [Pi driver](../pi-edit/prefix_fanout.py)

At the production 1 GiB expert headroom, the immediate-arrival control on the experimental image crossed the 256 MiB free-VRAM guard during the ordinary cohort. Host GPUs 1 and 2 had 74 and 1,048 MiB free. The benchmark stopped before any cohort result. The worker remained running, with zero restarts and zero Xids. No enabled-arm comparison exists at this reserve.

At 4 GiB, the enabled boot finished and graded all three ordinary tasks. During the shared-reference cohort it crossed the same guard, with 56 MiB free on GPU 1 and 4,148 MiB on GPU 2. The server logged six scratch allocation retries on the first inference card during that cohort and no terminal CUDA error. Those buffers ranged from 1,280 to 1,536 MiB. The worker remained running, with zero restarts and zero Xids. The last retry requested a 1,480 MiB buffer. The recovery pass reported 1,547 MiB physically free before the retry. The record contains no final grades, wall time or scheduler counters for this enabled cohort. The separately completed first-turn replay above supplies the evidence for the cold-prefix latency gain.

The expert headroom setting sizes the expert cache. The plain scratch retry instead asks for the buffer size plus 64 MiB and may evict expert slots until it reaches that physical target. The target explains how a successful retry can leave little free memory even with a 4 GiB expert setting. The sampling interval and concurrent allocations prevent assigning the exact 56 MiB reading to a single buffer. [Scratch allocation](../../src/runtime.rs) · [Physical recovery target](../../src/moe.rs)

| 4 GiB full Pi cohorts | Immediate before | Native wait | Immediate after |
|---|---:|---:|---:|
| Ordinary group wall, seconds | 158.27 | 121.32 | 156.66 |
| Ordinary generated tokens | 26,931 | 17,140 | 26,973 |
| Ordinary held-out grades / observed workflows | 3/3 · 3/3 | 3/3 · 3/3 | 3/3 · 3/3 |
| Shared-reference group wall, seconds | 162.92 | Guard stop | 190.12 |
| Shared-reference held-out grades / observed workflows | 3/3 · 2/3 | No receipt | 3/3 · 3/3 |

The ordinary first-request hashes matched by task on all three boots. All thirty enabled admissions bypassed waiting. Each ordinary task produced a different patch and tree on each boot. The difference in generated tokens and tool trajectories prevents attributing the ordinary wall-time change to the scheduler. The two shared-reference controls also matched first-request hashes by task. In the first control the model-variant edit passed the independent grader, but the agent never recorded a recognizable passing test rerun. All other completed tasks satisfied the workflow check. [Complete agent, guard and restoration receipts](../results/agents/round49-live-pi.json)

Both immediate 4 GiB controls finished their ordinary and shared-reference cohorts. Their minimum sampled free memory across the inference cards was 994 and 804 MiB. The controls also logged scratch retries. Agent trajectories differed even between these controls, so the single enabled guard stop does not establish that waiting caused the memory pressure. Across the seven round 48 boots, three native first-turn boots and four full-session boots, the monitored runs recorded zero Xids. Round 43 was restored and answered through both the native endpoint and LiteLLM. A release needs a completed shared-reference comparison with adequate physical memory throughout and the normal six-client performance and stability checks.
