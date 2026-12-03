# Round 60. Stalls during the visible answer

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

Use the same edit and frozen cold request bodies as Round 58, with three and five independent 24,640-token cold peers. At each load, repeat three fixtures with the mixed-prefill switch off / on / off on fresh boots of the same binary. The opening and closing controls bound each comparison. Record the time to first visible text as a pre-arrival baseline.

For the reader, measure the full interval between successive visible-text deltas that intersects the time from the earliest cold send through the last cold first output and again through the last cold completion. Include intervening reasoning in the elapsed wait. Retain clipped overlap and indicate when the visible stream ends before the cold window does. Compare the cold prime, cold TTFT, last cold completion, whole wave and visible event rate, with the same 20% target for the longest pause and 3% cost allowances as the original contention comparisons. Verify actual concurrent admission, output fingerprints, clean GPU operation and service restoration on every boot. [Round 58 comparison protocol](mixed-prefill-round58.md#scheduler-and-comparison)
