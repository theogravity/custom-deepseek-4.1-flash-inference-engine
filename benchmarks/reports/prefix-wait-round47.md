# Round 47 timing shared cold prefixes

**Continue with completion-based sharing as a prototype. Round 43 remains the latest checkpoint.** Three replayed first-turn requests from coding agents with a common long attachment finished in a median **8.26 s** when two waited for the leader to finish, versus **16.19 s** in the completed immediate-arrival control. All 28 tool responses across ten waves matched that control. Releasing followers at the leader’s *first output* was slightly faster and changed their actions. The last immediate-arrival control hit an NVIDIA Xid 31 virtual-read fault, leaving the completion comparison incompletely validated. [Per-request timings, outputs and snapshot comparisons](../results/agents/round47-prefix-wait.json)

## Latency on the three release boots

All three clients were ready at the same start time. In the middle boot, two known followers held their HTTP requests until the leader produced its first substantive output. Each follower then restored 49,152 tokens. Across the three cold waves we rotated the leader through the three tasks and used a fresh prefix for each wave. Each client’s time to first output and completion includes its wait. All 30 completed first-turn responses per boot finished by calling tools within the 512-token limit. The additional client was intentionally disconnected during prefill.

| Workload and metric | Immediate before | Wait on known cold matches | Immediate after |
|---|---:|---:|---:|
| Three cold shared waves, median whole-wave time | 16.00 s | 8.06 s | 16.04 s |
| Same waves, median of within-wave median first-output times | 14.73 s | 6.93 s | 14.79 s |
| Partial restore, whole-wave time | 9.65 s | 5.86 s | 9.59 s |
| Three fully warm repeats, median whole-wave time | 1.32 s | 1.26 s | 1.31 s |
| Ordinary edits without attachments, whole-wave time | 2.35 s | 2.34 s | 2.35 s |
| Same attachment with distinct session IDs, whole-wave time | 16.54 s | 16.52 s | 16.55 s |

The three cold waits each avoided repeating 98,304 input rows, or 60.0% of the first wave’s 163,948 input tokens. In the partial wave the control had already restored 24,576 tokens per client. Waiting saved another 49,152 rows across the two followers. The fully warm and independent clients used immediate dispatch in all three boots. Those controls measure run variability. A production classifier would need its own overhead and false-match tests. The cancellation test closed the leader’s connection while native metrics showed it was the sole prefilling request. Both followers completed on every boot. [Benchmark procedure](../pi-edit/README.md#timing-the-wait-for-a-shared-cold-prefix)

## Where the first-output version diverges

Both controls agreed on all 30 completed responses, including canonical tool arguments, reasoning, visible text, finish and usage. The wait changed four cold tool responses, their four warm repeats and one of the three partial-restore responses. Restoring each arm’s completed snapshots reproduced all 12 diagnostic responses from that arm. The changed calls altered the work Pi requested. For example, one self-update search broadened its filename filter and one model-variant edit replaced a search for a specific directory with a general directory listing. The benchmark recorded these proposed actions without executing them.

All 90 persisted snapshot keys occurred in each timed boot. Every payload checksum matched between the two immediate controls. At 49,152 rows all eight target snapshots and all eight DSpark sidecars matched across all three arms. At later boundaries (54,592 or 54,656 rows), eight target payloads and eight sidecars differed in the wait arm. In every differing target payload, the saved layer 0 window still matched and layer 1 was the first differing window. A stored window can reflect differences introduced earlier in the forward pass. [Offline snapshot comparison](../harness/analysis/prefix_snapshot_diff.py)

On a fresh release boot we seeded the disk tier with only the 49,152-token target and draft files from the immediate control. Three clients arrived together in each of four waves, restored 49,152 rows apiece, and completed without a separate decoding leader. All 12 responses matched the immediate controls, including the five whose tool calls changed with first-output release. One code-level lead is the head-parallel prefill path, which the production profile enables and the engine bypasses while a decoder is active. This experiment did not isolate that specific kernel decision. [Attention dispatch](../../src/attention.rs) · [Production settings](../harness/production.env)

## Waiting through the leader’s completion

Here the two followers waited until the leader’s complete SSE response before submitting their prompts. All three clients’ clocks still started together. The three cold waves finished in 8.30, 8.04 and 8.26 s. The median of the three within-wave median times to first output was 7.18 s, versus 14.93 s in the completed control. The partial-restore wave took 5.97 s versus 9.71 s. Both arms reused the same number of additional rows as in the first-output trial.

All 28 first turns in the completion-release boot matched the completed immediate control on tool calls, reasoning, visible text, finish and usage. All 80 persisted target/draft payloads matched byte-for-byte by verified checksum. The second immediate control completed six waves and its 18 responses also matched. Its first two cold waves took 16.29 and 16.12 s. It faulted during the third cold wave. The 16.19-to-8.26 s comparison uses the one complete control.

The known-group client waited through short tool-producing turns. Waiting for a long answer, classifying arbitrary live requests and handling an unrelated decoder that is already active still need measurements. A native prototype must preserve both prefix state and tool actions under those conditions.

## Service and memory guard

The cancellation check passed in the initial three-arm experiment. In a separate attempt at the completion-release comparison, a control crossed the benchmark’s 256 MiB free-VRAM guard on the final cancellation wave. GPU 1 had 244 MiB free and GPU 2 had 796 MiB free. The harness stopped the clients, drained the server and restored round 43. That boot contributes no timing or parity results to the completion comparison. The retry used three fresh private tiers, retained the same guard and scheduled the ten completion and restore waves on each boot. The separate cancellation test remains part of the first experiment.


During the retry’s final immediate control, host GPU 2 reported NVIDIA Xid 31, a virtual-read page fault. The native worker reported CUDA error 700 when retiring peer work. The last sample before the fault showed 1,062 and 998 MiB free on GPUs 1 and 2. This was a fresh prefix tier with plain scratch and the round 43 release settings. The faulting allocation remains unknown. We stopped GPU stress testing and restored the original production container. Its native endpoint and LiteLLM each returned the expected answer. [Recorded fault, free memory and service checks](../results/agents/round47-prefix-wait.json)
