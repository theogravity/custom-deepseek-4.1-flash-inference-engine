# Round 60. Stalls during the visible answer

On native SSE, interleaving decode with cold prefill reduced the median longest pause in the visible answer from about **3.88 s to 1.31 s** with three cold peers and from **6.45 s to 1.32 s** with five. All three three-peer triplicates passed. All three five-peer triplicates exceeded the 3% allowance for last cold completion. The operator later accepted this measured cost for the Round 60 production profile. [Production decision](round60-production-profile.md)

Round 58 measured a shorter pause in streamed reasoning under contention. All 27 loaded cold waves finished before the warm edit’s first visible text. Round 60 asks whether a reader who already has part of the answer sees a similar reduction when new prompts arrive. [Round 58 phase measurements](mixed-prefill-round58.md#reasoning-and-visible-answer-timing)

## Choosing an arrival point

The fixed native edit emitted 683 nonempty reasoning events followed by 816 nonempty visible events in each of the 12 saved Round 57 baseline waves. The new arrival point is the 32nd visible event, which was output event 715 in each archived stream. The live driver counts nonempty visible events as they arrive. [Native baseline](stream-gaps-round57.md)

The two previously graded Round 56 Pi cohorts contain six real coding sessions. Each of the six final replies had enough visible updates for the same trigger. All 44 intermediate turns finished with tool calls and emitted zero visible-text deltas. The fixture therefore targets reading the final answer. Tool-call responsiveness is a separate measurement. The archived Pi streams provide event counts and turn boundaries. Measuring inter-event pauses requires a fresh timed capture. [Round 56 workload](scratch-threshold-round56.md) · [Counts by task and cohort](../results/agents/round60-pi-visible-fixtures.json)

| Pi cohort | Graded turns | Tool turns without visible text | Visible deltas in final replies, flags / self-update / variant |
|---|---:|---:|---:|
| Ordinary edits | 22 | 19 | 138 / 153 / 210 |
| Shared-reference edits | 28 | 25 | 182 / 161 / 292 |

The same 50 saved responses were streamed over loopback through the installed Pi 1.4.0 OpenAI Completions provider. Its emitted updates reproduced the original reasoning and visible-text hashes and counts on every turn (39,966 reasoning and 1,136 visible updates in total). On each of the six final replies the replay server held back visible event 32 until Pi emitted event 31, then held back event 33 until Pi emitted event 32. This verifies incremental delivery to the Pi provider consumer. Terminal rendering and GPU latency require their own observations. The private workstation archive `~/.cache/ds4-flash-rs/profiles/round60-visible-pi-applicability-20261203` retains the replay scripts, provider profile, version and digests. Its manifest SHA-256 is `489ed25d2da60634132258972ebd54c44d1556bb238910afa081ef58bfc30c20`.

## Native comparison

The study reused the edit and frozen cold request bodies from Round 58, with three or five independent 24,640-token cold peers. The six fixed fixtures ran in order 2, 3, 5, 6, 8, 9. Each ran off / on / off on fresh boots of the same candidate binary, with the mixed-prefill switch as the sole setting change. The client released the cold peers on the warm edit’s 32nd visible event.

The longest pause is the full interval between consecutive nonempty visible-text deltas intersecting the window from earliest cold send to last cold first output, and again through last cold `[DONE]`. First output can be reasoning or visible text. Any intervening reasoning counts toward the elapsed wait between visible events. The records retain clipped overlap and flag when the visible stream ends before a cold endpoint. The common visible-event rate counts received visible deltas over the shortest send-to-last-`[DONE]` duration in each triplicate, applied from the earliest cold send on each boot. [Round 58 comparison protocol](mixed-prefill-round58.md#scheduler-and-comparison)

## Measurements

Each cell is the median at that boot position across the three fixtures at the indicated load. Values are off / on / off. Cold TTFT starts at each cold request’s start and ends on its first nonempty output. Time to last cold output and `[DONE]` starts at the warm stream’s trigger. The whole wave starts at the warm request and ends when both the warm request and all cold peers have finished. The isolated cold prime runs before the wave.

| Measure | Three cold peers | Five cold peers |
|---|---:|---:|
| Longest visible pause through last cold first output (s) | 3.874 / **1.314** / 3.884 | 6.446 / **1.317** / 6.447 |
| Longest visible pause through last cold `[DONE]` (s) | 3.874 / **1.314** / 3.884 | 6.446 / **1.317** / 6.447 |
| Median cold TTFT (s) | 8.054 / 8.123 / 8.058 | 13.335 / 13.482 / 13.326 |
| Worst cold TTFT (s) | 8.072 / 8.250 / 8.058 | 13.336 / 13.752 / 13.326 |
| Time to last cold first output (s) | 8.073 / 8.251 / 8.058 | 13.336 / 13.752 / 13.326 |
| Time to last cold `[DONE]` (s) | 8.345 / 8.519 / 8.327 | 13.707 / 14.435 / 13.701 |
| Whole wave (s) | 13.145 / 13.153 / 13.131 | 18.478 / 18.498 / 18.472 |
| Common visible-event rate (deltas/s) | 9.609 / 12.490 / 10.929 | 6.861 / 9.854 / 6.663 |
| Cold prime total (s) | 7.606 / 7.560 / 7.566 | 7.572 / 7.566 / 7.570 |
| Cold prime decode (tokens/s) | 273.77 / 275.89 / 275.39 | 275.11 / 275.19 / 275.32 |
| Warm request to first visible text (s) | 3.753 / 3.756 / 3.759 | 3.755 / 3.752 / 3.757 |

Warm first visible text was a pre-arrival baseline. Each warm stream began reasoning about 53 ms after request start and emitted 683 reasoning and 816 visible deltas. The 31 visible intervals before the trigger yielded median rates of 233.5 / 234.1 / 231.6 deltas/s with three peers and 232.6 / 233.3 / 234.3 deltas/s with five. All 18 boots had full visible coverage through both cold endpoints and the common rate window. Each boot’s longest gap through the last cold first output was also its longest through last cold completion.

## Admission, integrity and release decision

All 18 boots completed with qualified concurrent admission. The native peak was four with three peers and six with five. Server samples showed the warm request decoding while all cold peers were resident and prefilling. The warm edit restored 25,600 of 25,625 prompt tokens. The cold requests restored zero and contributed 73,920 or 123,200 uncached tokens per wave. The prime and warm request each generated 1,500 tokens and each cold peer generated 16. All 108 streams matched their Round 57 oracle and their same-fixture controls on the request body, visible and reasoning hashes, full usage and finish reason.

On the enabled boots the scheduler bounded 7–8 mixed turns and deferred 11–15 prefill steps at three peers, and bounded 14 turns and deferred 50 steps on each five-peer boot. Both counters stayed at zero on every disabled boot. The GPU ownership and fault checks passed on every boot. The original Round 43 container was restored after each boot and answered both native and proxy health probes.

The prespecified rule required both visible pauses to shrink at least 20% against each control, with at most a 3% increase in the timing costs or a 3% drop in the relevant rates. Across both sets of controls the pauses shrank **65.7–66.3%** with three peers and **79.6%** with five. The common visible-event rate changed by **0–30.0%** and **+29.8–68.8%**, respectively. Three-peer comparisons passed all gates. At five peers, last cold `[DONE]` took **5.09–5.67% longer** across all six control comparisons. Fixtures 3 and 6 also exceeded the 3% allowance for both worst cold TTFT and time to last cold first output against each control. Median cold TTFT rose by 0.81–1.22% at five peers and whole-wave time rose by 0.08–0.22%. The repeated five-peer cold cost exceeded the diagnostic’s allowance. Round 59’s one-peer result still passes its own prespecified test. [Round 59 decision](one-peer-round59.md) · [Round 60 per-boot measurements and gates](../results/agents/round60-visible-answer.json)

The native timing boundary is individual SSE arrivals at the benchmark client. The Pi fixture audit above measured delivery through the provider during CPU replay. Live Pi and terminal rendering are separate measurement boundaries.

The private archive `~/.cache/ds4-flash-rs/profiles/round60-visible-answer-20261203` retains raw streams, receipts, source and guards. Its manifest SHA-256 is `f8408538fbc72c2ec1a8f42780c9dc81a8ae9abb0f2f26c078e7b1ebc5bc2c22`. Read-only, networkless replay from that archive reproduced the published JSON byte for byte, with SHA-256 `eb67d6bc558690a10ba4d368d0e920ee8593138d45b2449261b25acdee9886d3`.
