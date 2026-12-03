# Round 52 checkpoint qualification

Round 51 protected large scratch allocations at 4 GiB of expert headroom. Round 52 tests whether a smaller reserve preserves the cold shared-prefix gain while leaving more experts resident for decode. The candidate uses the image built from `9db5d36`, plain scratch, stream-ordered expert slots, preflight on cache misses of at least 256 MiB, a 512 MiB physical scratch reserve and a 10 s maximum prefix wait. The production control runs the shipped round 43 image and its 1 GiB expert headroom. All hardware runs use the two 600 W RTX PRO 6000 inference GPUs, host indices 1 and 2. [Round 51](scratch-preflight-round51.md)

**Decision.** Retain the shipped round 43 checkpoint. Waiting cut the median time to first output for the first three shared-prefix requests by 65%. The 2 GiB candidate hit the live ordinary memory guard. The 3 and 4 GiB candidates fell outside the 3% long-context throughput allowance against both of their surrounding production controls.

## Frozen Pi requests at 2 GiB

All 21 ordinary replay requests matched round 51, including the two that had no complete original source response. All bypassed prefix waiting. The 165 traced large initial allocations succeeded. The lowest physical free memory immediately after one was 513.25 MiB on host GPU 1 and 1,587.25 MiB on GPU 2. The external watchdog sampled minima of 680 and 2,028 MiB. On that server, six-client coding decode was 541.2 upstream / 531.5 shared tok/s over six measured waves. The two essays and six ~101k contexts completed. The prime took 47.62 s and the following decode wave ran at 191.5 tok/s. This sequence had allocation tracing enabled.

Of the 165 initial checks, 31 encountered pressure, all on GPU 1. They spent 350 ms draining and reclaiming memory in total, with a longest check of 21.5 ms. All 21 actual response fingerprints also match both complete Round 51 ordinary runs and all 15 available responses from its interrupted final run.

The independent shared-reference fixture sent the same 24 request bodies at the same recorded offsets on each fresh server. Only the prefix wait changed. The first three requests arrived within 6.1 ms.

| Shared-reference fixture | Before, wait off | Wait on | After, wait off |
|---|---:|---:|---:|
| First three requests, median time to first output | 23.62 s | **8.22 s** | 23.66 s |
| First three requests, all finished | 30.61 s | **10.67 s** | 30.70 s |
| First eight requests, all finished | 32.47 s | **18.09 s** | 32.59 s |
| Last of 24 completions | 177.233 s | 177.217 s | 177.202 s |
| Outputs matching the original source | 23 / 24 | 24 / 24 | 23 / 24 |

Both disabled controls produced identical output fingerprints. On request 23 they stopped after 3,423 output tokens. The enabled arm reproduced the archived tool call after 4,982 tokens. All 24 enabled responses matched each of the three Round 51 reference runs. Median first-output time across the first eight requests was 16.55 / 3.02 / 16.61 s in arm order. Two cold followers used the donor's checkpoint, matching 98,304 rows between them. Reuse rose from 1,019,904 to 1,191,936 tokens and unrestored rows fell from 420,127 to 248,095. The full replay includes long gaps fixed by the frozen schedule. The initial group shows the benefit to clients arriving together. The gains at the start coexisted with nearly identical full replay times.

## Live Pi edits at 2 GiB

New Pi sessions implemented three Go edits concurrently. Each task had a visible workflow and a held-out grader. The ordinary arm admitted and captured 14 requests. Eleven streams completed before the 256 MiB watchdog stopped the client, leaving all three grades unavailable. All 14 bypassed prefix waiting. The shared-reference arm admitted and completed all 27 requests in 163.50 s. Flags, self-update and variant passed their workflows and held-out tests in 11, 7 and 9 turns. Two followers completed their waits with 98,304 matched rows. The remaining 25 requests bypassed waiting. Times from these live conversations depend on the sequence of model-generated edits.

| Event on host GPU 1, ordinary arm (UTC) | Initial request | Free memory observed |
|---|---:|---:|
| 08:07:45.593568, preceding watchdog sample recorded | | 2,446 MiB |
| 08:07:47.604453, large allocation succeeded | 968 MiB | 529.25 MiB |
| 08:07:47.605481, small allocation returned CUDA out of memory | 151.25 MiB | 127.25 MiB |
| 08:07:47.617973, reservation retry succeeded after idle scratch recovery | 151.25 MiB | 1,185.25 MiB |
| 08:07:47.653005, watchdog sample recorded | | **128 MiB** |

GPU 2 had 2,048 MiB and 2,054 MiB free in the two watchdog samples. The watchdog timestamps the completed memory and PID queries, so the recorded time cannot establish which allocation coincided with the GPU query. The trace leaves the 402 MiB fall between the successful large allocation and the failed small allocation unattributed.

All 80 large ordinary checks succeeded on the initial attempt, leaving at least 515.25 MiB immediately after allocation. Four smaller initial requests on GPU 1 returned CUDA out of memory and succeeded on reservation retry. Two requested 64.375 MiB and observed 41.25 and 37.25 MiB free. Two requested 151.25 MiB and observed 127.25 MiB free. In the live reference arm all 363 large checks succeeded, and the sampled minima were 588 / 1,638 MiB. Four small initial requests also needed reservation retries there. They observed 25.25, 27.25, 41.25 and 193.25 MiB free. Successful live grading and polling every two seconds can both miss transient allocation pressure.

## Fresh production-shaped screen

Each fresh boot started with an empty private prefix tier. Scratch tracing, overlap diagnostics, and prefill, step and restore timing were disabled. The production controls cloned the installed round 43 settings on the shipped image. The candidates used the round 51 image, scratch preflight, the 512 MiB margin, bounded prefix waiting and the specified expert headroom. Differences versus production therefore measure the combined settings. Each boot ran two essays, six concurrent ~101k-token cold primes, three C6 decode waves of 4,800 output tokens each, then seven C6 coding waves. The first coding wave warmed the server. The shared rate divides total completion tokens minus one per client by the time from the earliest first output to the last completion. The upstream rate divides total completion tokens by the longest individual stream duration after first output.

| Arm, in run order | Prime (s) | Long-context decode (tok/s) | Warm shared (tok/s) | Warm upstream (tok/s) |
|---|---:|---:|---:|---:|
| Production before | 46.421 | 223.3 | 536.50 | 546.00 |
| 2 GiB | 46.419 | 217.0 | 527.15 | 532.33 |
| 4 GiB | 46.362 | 203.5 | 515.65 | 524.94 |
| Production middle | 46.451 | 224.5 | 530.31 | 539.90 |
| 3 GiB | 46.473 | 211.9 | 523.74 | 528.49 |
| Production final | 46.521 | 223.7 | 529.51 | 534.62 |

All six boots matched on both essay digests, all 24 prime/decode content and reasoning fingerprints, and all 42 coding outputs. Each admitted 26 burst requests and 42 coding requests and reused 1,818,624 and 921,600 tokens respectively. All six finished with zero watchdog stops, cleanup drain faults or kernel faults. After the closing control, the original round 43 container was healthy on the same host boot, with zero restarts. Both native inference and the LiteLLM proxy returned the expected answer of 4.

Each of the first two candidates was bracketed by the initial and middle production controls. At 2 GiB, long-context decode fell 2.82% and 3.34% against those controls. At 4 GiB, it fell 8.87% and 9.35%. The 3 GiB candidate fell 5.61% below the middle production control and 5.27% below the final one. One boot per candidate and a handful of measured waves establish the screen result on this machine. They provide no confidence interval for smaller timing differences.

## Release decision

Round 43 remains the production checkpoint. The 2 GiB candidate hit the live ordinary memory guard, and the higher-headroom candidates lost long-context decoding throughput. Round 52 stopped testing the 3 GiB and 4 GiB candidates at the timing screen. Round 51 had already run live edits at 4 GiB and passed four of the six held-out tasks. The optional 1 GiB candidate and the final candidate qualification for six-session concurrency, full context, the current feature suite and deployment were not run.

Native waiting improved cold sibling latency and reproduced all 24 archived reference responses with the 2 GiB diagnostic settings. The ordinary guard tripped with all waits bypassed. A wait-only release on the production allocator still lacks an isolated production-shaped qualification. Large-allocation preflight preserved its immediate physical margin on the frozen ordinary trace. The live small-allocation failures limit the claim to the checked allocations.

## Reproducing the comparison

The public packet records the image and binary hashes, harness manifests, per-arm response comparisons, memory samples and throughput summaries. The shipped image is `sha256:e11549c6be62aeee9f2b26f725ed15c2a2c464b79f56b48afb434d5b718f1588`. The candidate is `sha256:3320ec89787b66246d4a7ad4c4c92cee3333bb82ffa09f9eafaa960ae6c01751`. [Machine-readable Round 52 results](../results/agents/round52-checkpoint-qualification.json)

The workstation archive is `~/.cache/ds4-flash-rs/profiles/round52-checkpoint-20261202`, mode 0700. Its private receipt index identifies the original files and digests. Keep the raw Pi prompts, SSE responses, tool calls and server logs there. The archive excludes prefix cache volumes, environment files and CUDA dumps. For an offline audit, follow the archived packet reproduction instructions and verify the published digests against the receipts. For a hardware repeat, use the frozen fixtures, pinned images and matching runner for each experiment. The runner checks GPU ownership, takes the benchmark lock, uses private prefix storage, drains the workload, restores the original container and verifies native and proxy inference. Record both the workload and restoration outcomes.

The setup logs record three pre-workload interruptions. The first ordinary attempt stopped while verifying Docker environment entries. A live precheck later rejected unexpected GPU process IDs, and a retry encountered an existing temporary directory. Their logs are retained separately from the completed runs. The live ordinary 128 MiB guard was a workload outcome and remains part of the qualification decision.
