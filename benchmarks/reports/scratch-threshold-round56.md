# Round 56. Protecting smaller scratch allocations

Round 52 hit a memory floor during three concurrent live coding sessions while all 14 requests bypassed prefix waiting. Four first attempts to allocate buffers of 64.375 or 151.25 MiB failed. The allocator recovered every time. We tested whether checking physical free memory before those smaller allocations would preserve the 512 MiB scratch margin at 2 GiB expert headroom.

The candidate build changes the minimum capacity at which a plain scratch miss checks available memory. The cutoff is configurable and defaults to 256 MiB. This experiment tested 256 / 64 / 256 MiB on fresh boots of the same image. When a check detects pressure, the existing policy drains outstanding work, releases idle scratch and evicts expert slots as needed. The measured capacity is the rounded allocation size. A cache hit has no new allocation. All arms used plain scratch, stream-ordered expert slots, the existing 10-second bounded sibling wait and a private empty prefix tier. Foreground prefix discovery was disabled.

## Ordinary edits

The client dispatched the 14 original Round 52 Pi request bodies at their recorded monotonic offsets. Eleven requests had complete original responses. Rounds 52 and 56 both traced first-allocation OOMs, but the Round 56 build traced initially successful allocations down to 64 MiB on every arm. The older build sampled initially successful allocations only at 256 MiB and above. The two-second external watchdog and CUDA's observations immediately around a scratch allocation cover different instants.

| Ordinary replay | 256 MiB before | 64 MiB | 256 MiB after |
|---|---:|---:|---:|
| Completed requests | 14 | 14 | 14 |
| First-allocation OOMs on host GPU 1, 64 to under 256 MiB | 4 | **0** | 3 |
| Successful initial allocations in that range leaving under 512 MiB | 13 | **0** | 17 |
| Minimum CUDA free memory immediately after a successful allocation in that range | 45.25 MiB | **519.25 MiB** | 33.25 MiB |
| Minimum free memory sampled by watchdog, GPUs 1 / 2 | 1,140 / 2,032 MiB | 1,220 / 2,038 MiB | 1,106 / 2,038 MiB |
| First dispatch to last completion | 80.59 s | 80.49 s | 80.09 s |

All 11 complete source fingerprints matched in every arm. All three runs also agreed on the other three responses. All 14 admissions bypassed prefix waiting. Each arm exercised both historical failure sizes. The first control failed twice at each size, the second control failed once at 64.375 MiB and twice at 151.25 MiB, and all seven recovered on retry. The closing control also recorded one recovered first-allocation OOM on a 57.9375 MiB buffer outside the tested range, with 23.25 MiB physically free. Across all sizes, the two controls therefore had four first-allocation OOMs each. The treatment had zero at every observed size. The treatment successfully allocated those sizes 6 and 19 times respectively in the watchdog window on host GPU 1. Across all measured sizes and both GPUs, it recorded zero failed initial allocations and zero successful observed allocations below the 512 MiB margin. The frozen ordinary replay established a physical-memory improvement. Whole-replay elapsed times differed by less than half a second.

## Shared-reference replay

All three fresh boots completed all 27 requests. On host GPU 1, the 256 / 64 / 256 MiB arms recorded **5 / 0 / 2** initial OOMs across all scratch sizes. Two opening-control failures were below 64 MiB. Among initially successful allocations in the newly covered range, **57 / 1 / 49** left less than 512 MiB free. Their lowest free-memory readings were **31.25 / 511.25 / 21.25 MiB**. The one treatment undershoot was 0.75 MiB. A pre-allocation check cannot reserve the subsequent free-memory reading. Watchdog minima on GPUs 1 / 2 were 1,154 / 1,630, 1,470 / 1,972 and 1,298 / 1,952 MiB.

The treatment reproduced all 27 opening-control responses. The two controls agreed on 22 and differed on five. All 22 repeatable control responses matched the treatment, including tools and arguments. Against the original live Pi capture, the arms matched 19 / 19 / 24 responses. All three reused 1,363,968 input tokens and matched 98,304 rows on the two deferred siblings. The opening control and treatment recorded both waits as interrupted. The closing control recorded both as completed. Median time to first output for the first three requests was 8.85 / 8.82 / 8.07 s. The whole replay took 181.45 / 181.38 / 162.95 s. These timing and output differences were already present between the two controls.

## Fresh live coding sessions

Three Pi agents edited disposable Go worktrees in each cohort and ran visible and held-out tests. All six tasks passed the expected workflow, completed their streams and passed the held-out grader.

| Live cohort at 64 MiB | Complete streams / admissions | Wall time | Watchdog minimum, GPUs 1 / 2 | Native prefix waits |
|---|---:|---:|---:|---|
| Ordinary edits | 22 / 22 | 165.03 s | 706 / 2,036 MiB | All 22 bypassed |
| Shared-reference edits | 28 / 28 | 175.16 s | 552 / 1,516 MiB | Two completed, 98,304 matched input rows, 26 bypassed |

Neither live cohort recorded a first-allocation OOM or a post-allocation reading below 256 MiB. On GPU 1, ordinary / shared-reference recorded 256 / 454 successful initial allocations in the newly protected size range during the watchdog window. One / three readings immediately after these allocations were below 512 MiB. Both minima were 511.25 MiB. Round 52's ordinary live session stopped before grading, after 11 of 14 streams completed. Fresh agents can make different edits and take different numbers of turns. The frozen replay supplies the matched-output comparison.

## Trace-off throughput

The first candidate attempt completed its six-client cold prime in 46.52 s, then the ownership monitor saw a second process on host GPU 1. It stopped the run before it had a complete decode wave. The final watchdog sample reported 2,822 / 2,534 MiB free. The candidate drained cleanly, recorded zero kernel Xids and restored the original healthy Round 43 service. The additional PID had exited by the operator check. It appeared at 12:04:10 UTC, almost exactly one hour after the separate Round 55 startup interruption at 11:04:09. The system journal recorded a RustDesk server launch at both times. The exited PIDs' executables were not available to verify attribution. The desktop service was left as configured.

The initial clean Round 43 control measured 46.54 s for the prime, 221.2 tok/s for long decode and 535.91 / 536.26 shared / upstream tok/s for warm coding. We retained both attempts and restarted a complete three-boot comparison. Only the subsequent contiguous Round 43 / candidate / Round 43 runs enter the speed decision.

| Fresh trace-off sequence | Round 43 before | 2 GiB, 64 MiB cutoff | Round 43 after |
|---|---:|---:|---:|
| Six simultaneous ~101k cold primes after two essays | 46.61 s | 46.37 s | 46.46 s |
| Median six-client long decode, aggregate tok/s | 224.8 | **219.4** | 226.4 |
| Median six-client warm edits, shared tok/s | 535.38 | 531.55 | 530.31 |
| Median six-client warm edits, upstream tok/s | 545.23 | 541.27 | 539.96 |

The speed allowance required each measured rate to remain within 3% on the slower side of both production controls. Long decode fell 2.40% versus the opening control and **3.09% versus the closing control**. The latter required at least 219.608 tok/s. Prime times and both editing rates met the allowance. Both essays, all 24 prime/decode outputs and all 42 warm-edit outputs matched both controls.

## Decision

Retain Round 43 as the default. The 64 MiB cutoff prevented the observed first-allocation OOMs in both frozen comparisons. Neither fresh live Pi cohort recorded a first-allocation OOM. The 2 GiB profile still missed the existing long-decode allowance. The ten-boot release suite was conditional on the cost comparison and did not run for this profile. The 65% reduction in first-output latency on cold sibling requests comes from the separate wait-on / wait-off comparison in round 52. Round 56 held that wait fixed throughout its frozen A/B tests.

The experimental image is `sha256:f4fd9e195fc0b0a6de5b041af771b2f1642c02bd97e67f11d5b0720cc32bce12`, built from `79c7573a906172f8dfcf0024d370eb3796102f7c`. The released image is `sha256:e11549c6be62aeee9f2b26f725ed15c2a2c464b79f56b48afb434d5b718f1588`. The public packets contain size-by-device allocation observations, output digests, both cost comparisons and a separate receipt for the interrupted candidate. The workstation archive is `~/.cache/ds4-flash-rs/profiles/round56-scratch-threshold-20261203/`. [Frozen comparisons](../results/agents/round56-scratch-threshold.json) · [Live task and throughput receipts](../results/agents/round56-qualification.json) · [Round 52 latency](checkpoint-qualification-round52.md)
