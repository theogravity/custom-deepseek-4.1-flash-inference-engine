# Round 51 physical headroom before large scratch allocations

Round 50 found that a new plain scratch allocation could succeed with only 17.25 MiB left on the first inference GPU. The 512 MiB recovery target applied only after an allocation failed. Round 51 tests whether the engine can preserve that room on the first attempt without losing the cold-prefix gain. [Round 50 measurements](scratch-margin-round50.md)

On a cache miss requiring at least 256 MiB of capacity, the experimental allocator queries CUDA for physical free and total memory on the target device. If the buffer and reserve fit, it allocates immediately. Under pressure it drains both execution devices, releases idle scratch, measures again, and evicts eligible expert slots for the remaining deficit. A target larger than total device memory fails before reclamation. The check samples free memory at allocation time. Other allocations can still consume it afterward. Pool hits, smaller requests and stream-ordered scratch follow their existing paths. The switch defaults to off. [Allocator implementation](../../src/moe/scratch_preflight.rs) · [Engine configuration](../../docs/engine.md)

## Matched replay

The fixed-arrival runs used the archived 21 ordinary and 24 shared-reference Pi requests from round 50. Each fixture had three fresh boots on the same binary with the check disabled, enabled, then disabled. Each boot used plain scratch, 4 GiB of expert headroom per inference GPU, a 512 MiB scratch recovery margin, the 10 s native prefix wait, and the same allocator and prefix tracing. A separate GPU sampler stopped a workload if either card reported less than 256 MiB free. The allocator trace catches dips between samples. Both inference GPUs ran at 600 W.

The open-loop replay sends the original request bytes at the recorded intervals even when a preceding turn is still outstanding. The time from first dispatch to last completion therefore includes the source's idle periods. Each response receipt covers usage, finish reason, visible output, reasoning and tools. The ordinary capture has 19 complete source fingerprints and two requests with no complete source output. For those two, the arms can still be compared with one another. [Capture and replay procedure](../pi-edit/README.md)

| Frozen fixture, host GPU 1 | Before, off | Preflight on | After, off |
|---|---:|---:|---:|
| Ordinary requests completed / admitted | 21 / 21 | 21 / 21 | 15 / 18, guard |
| Lowest free MiB immediately after a traced large initial allocation | 79.25 | **517.25** | 241.25 through drain |
| Traced large successful allocations below 512 MiB, either GPU | 11 | **0** | 4 through drain |
| Lowest GPU 1 free MiB in external samples | 308 | 876 | **244**, guard |
| Elapsed to last ordinary completion, s | 188.83 | 184.93 | 57.39 before stop |
| Shared-reference requests completed / admitted | 24 / 24 | 24 / 24 | 24 / 24 |
| Lowest free MiB immediately after a traced large initial allocation | 109.25 | **513.25** | 89.25 |
| Traced large successful allocations below 512 MiB, either GPU | 17 | **0** | 18 |
| Lowest GPU 1 free MiB in external samples | 2,920 | 3,804 | 4,034 |
| Elapsed to last shared-reference completion, s | 177.188 | 177.192 | 177.190 |

All 45 candidate responses matched the corresponding first control, including both ordinary responses without a complete source baseline. Across the six arms, 125 responses had complete source fingerprints and all 125 matched. The remaining four completed responses were the two source-incomplete requests on the first ordinary control and the candidate. The last ordinary control reached the watchdog at 57.65 s; three requests were in flight. The allocator trace includes work that drained after the client stopped. The 241.25 MiB reading was logged about 19 ms after the guard receipt. The external sampler and Docker log clocks provide approximate alignment.

From worker startup through replay drain, the candidate checked 173 allocations on the ordinary boot and 304 on the shared-reference boot. Each total includes ten startup checks. Eighteen ordinary and 29 shared checks needed pressure relief, all on host GPU 1. The ordinary checks reclaimed 14.79 GiB of idle scratch cumulatively and evicted 389 eligible expert slots. The shared checks reclaimed 24.97 GiB and evicted 613 slots. The sums include memory that was released and acquired again over time. Across each full measurement window the checks took 201.48 ms and 330.58 ms, respectively, including 193.53 and 317.49 ms under pressure. The median fast check on host GPU 1 took 46 and 43 µs. The largest pressure check took 20.37 and 26.60 ms.

Every shared-reference arm admitted two waiting followers and matched 98,304 prefix rows. Its final input arrived at 174.925 s in the fixed schedule. Ordinary traffic produced zero native waits. Median paired changes in time to first output from the first control were −9.07 ms on ordinary and −0.11 ms on shared. The varied overlap and fixed input schedule limit the speed conclusions from replay. [Per-request and per-allocation receipts](../results/agents/round51-scratch-preflight.json)

## Six-client cost and burst

Each completed ordinary arm continued on the same server with seven six-stream, 25.6k-token coding waves, followed by two essays, a six-way ~101k-token cold prime and one long-context decode wave. The first coding wave warmed the server. The primary replay log was closed before the cost workloads. The last control stopped during the primary replay.

| Workload | First control | Preflight on |
|---|---:|---:|
| Median six-client coding decode over six measured waves, aggregate tok/s | 520.0 | 528.6 |
| Median shared-window coding decode, aggregate tok/s | 510.8 | 523.8 |
| Six-client ~101k prime after essays, s | 46.79 | 46.47 |
| Following six-client long-context decode, aggregate tok/s | 168.0 | 176.0 |

The 42 coding outputs, both essay digests, all six prime outputs and all six long-context decode outputs matched between runs. The comparison provides one completed timing pair at 4 GiB expert headroom. The 1.6% coding difference and the single long-context wave do not establish a repeatable speedup over round 43 at its 1 GiB setting. [Workload settings, outputs and timing](../results/agents/round51-scratch-preflight.json)

## Full Pi coding tasks

After the frozen comparisons, each live cohort used its own fresh boot with preflight enabled. Pi ran the three original coding tasks in parallel, including tool calls, edits, visible test runs and an independent grader. The initial request bytes matched the recorded inputs by task. Later prompts included the edits and tool results from that run.

| Cohort | Model streams completed | Cohort time | Host GPU 1 / 2 minimum sampled free MiB | Held-out tasks passed |
|---|---:|---:|---:|---:|
| Ordinary | 28 / 28 | 187.67 s | 1,140 / 3,842 | 2 / 3, flag parser failed |
| Shared repository reference | 27 / 27 | 162.71 s | 3,234 / 4,060 | 2 / 3, self-update failed |

Both shared-prefix followers resumed from the donor, reusing 98,304 rows between them. The 334 ordinary and 370 shared traced large successful allocations all left at least 512 MiB free. Host GPU 1 minima after a large initial success were 515.25 and 513.25 MiB. All six tasks completed their visible test workflows. The ordinary and shared-reference trajectories differ from previous rounds, so the cohort times alone do not measure how much time prefix waiting saved. [Task, allocator and restoration receipts](../results/agents/round51-scratch-preflight.json)

The isolated Go grader reproduced both failures from the captured tool edits. The final source and workspace tree hashes matched the live submissions. The ordinary flag parser treated the quoted value in `--name="two words"` following a tab-separated `--help` as evidence that the entire second token was quoted. It consumed the option as a value for `--help` and returned an empty string for `--name`. The shared-reference self-update implementation treated the executable basename `go-build102` in `/opt/tools/go-build102` as a Go build directory. Each submission failed one of six held-out examples.

After restoring round 43, we sent the same wire bytes for the first ordinary edit-producing turn to the native endpoint. Its usage, reasoning and tool-argument fingerprints differed from the candidate's live response. During the second turn the external guard sampled **158 MiB** free on host GPU 1 and stopped the client. The third request was never sent. This comparison changed the engine revision, expert headroom and concurrency. It provides one comparable response and cannot isolate an allocator effect on generation. Both native and LiteLLM checks passed afterward on the same production container, with zero worker restarts and zero kernel Xids. [Grade reproductions and checkpoint probe](../results/agents/round51-scratch-preflight.json)

## Checkpoint decision

Keep the preflight available behind `DS4_SCRATCH_PREFLIGHT=1`. It protected the measured large allocations and allowed both live cohorts to finish with 4 GiB of expert headroom. The smaller production headroom, held-out results and a repeatable speed gain over round 43 remain release questions. Round 43 is still serving. The earlier virtual-read fault did not recur in these eight experimental boots; its original faulting allocation remains unidentified.

The release-feature host suite passed 129 tests with 54 GPU/model tests skipped in that invocation. The verified image binary was built from `9db5d36`. The raw benchmark and reproduction receipts are in the private workstation archive `~/.cache/ds4-flash-rs/profiles/round51-scratch-preflight-20261202`. The archived round 50 fixtures are the source for the frozen runs. [Machine-readable results](../results/agents/round51-scratch-preflight.json) · [Next experiments](../../TODO.md#next-experiments)
