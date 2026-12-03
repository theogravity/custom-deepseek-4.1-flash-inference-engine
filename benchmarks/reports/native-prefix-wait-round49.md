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

All 114 persisted target and draft files matched byte-for-byte across the three boots, including all 80 standard files from round 48. All 13 waves on every boot passed the protocol checks. All 36 completed requests per boot matched in usage, finish reason, reasoning, visible answer and canonical tool actions, plus the one planned cancellation. The worker stayed up with zero restarts and the kernel journal recorded zero Xids on all three boots. Each arm recovered one 1,600 MiB pooled scratch allocation on the unrelated-decode wave. The retry evicted 35 / 80 / 134 slots. Minimum sampled free GPU memory across the pair was 942 / 3,984 / 1,136 MiB. [Request receipts, metrics and snapshot comparison](../results/agents/round49-native-prefix-wait.json)

The production-feature Rust suite passed 118 host tests, with 54 hardware or model tests ignored in that invocation. The five new benchmark-client tests passed. A separate build without the production recipe features failed to link six recipe functions on both the pre-repair revision and the candidate.
