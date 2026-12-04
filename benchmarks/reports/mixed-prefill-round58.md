# Round 58. Streaming latency during concurrent cold prefill

A warm code edit was already streaming when three or five independent 24,640-token prompts arrived. Giving the edit a decoding turn between large prefill chunks reduced its longest pause from 3.87 or 6.44 seconds to about 1.31 seconds. The slowest cold client waited slightly longer for its first output. All six contention comparisons passed the predeclared timing and output checks. One of the six low-load comparisons missed the warm-stream delta-rate floor. The Round 58 decision retained Round 43.

## Scheduler and comparison

The experimental binary was built from the deployed Round 43 revision `95667ea` plus scheduler revision `2a4f179`. With `DS4_MIXED_PREFILL_TURNS=1`, a turn with a ready decoder and multiple ready prefills selects all ready decoders and one prefill. Subsequent turns rotate across resident prefill slots. The switch defaults to off. Both arms used the same image, plain scratch, 1 GiB expert headroom per GPU and the production chunk sizes.

Each fixture ran on three fresh boots in disabled / enabled / disabled order. The cold prime and warm edit shared a 25,625-token body. The edit restored 25,600 tokens and generated 1,500. After its 32nd nonempty output delta, the client sent the cold prompts concurrently. Each cold prompt restored zero tokens and generated 16. Server samples showed the warm decoder and all three or five cold prefills resident concurrently on every selected loaded boot. Request bytes, visible content, reasoning, finish and usage had to match across each triplicate. We measured the full interval between successive nonempty warm-stream deltas whenever it intersected the window from the earliest cold send through the last cold first output. We repeated this comparison through the last cold completion. Both windows had to be fully observed, with the longest gap at least 20% shorter than in each control. Cold-client latency, total runtime, cold-prime performance and the warm stream’s output-delta rate in the common arrival window each had a 3% allowance.

## Contention results

Values are medians across the three fixture repeats at each load, always in disabled / enabled / disabled order. Cold TTFT starts at the individual request. Last cold completion starts at the warm stream’s trigger. Whole-wave time includes the warm request and all cold peers. A streamed output delta can contain more than one token.

| Measure | Three cold prompts | Five cold prompts |
|---|---:|---:|
| Longest pause on the active stream (s) | 3.873 / **1.306** / 3.879 | 6.436 / **1.310** / 6.430 |
| Median cold TTFT (s) | 8.031 / 8.080 / 8.063 | 13.308 / 13.403 / 13.318 |
| Worst cold TTFT (s) | 8.031 / 8.200 / 8.063 | 13.308 / 13.654 / 13.318 |
| Last cold completion (s) | 8.258 / 8.427 / 8.293 | 13.616 / 13.885 / 13.622 |
| Whole wave (s) | 13.095 / 13.166 / 13.145 | 18.418 / 18.406 / 18.420 |

The enabled scheduler bounded eight turns and deferred 15 individual prefill steps on each three-prompt run. At five prompts it bounded 14 turns and deferred 50 steps. Every warm and cold response matched both controls. Across individual fixtures the largest time increase against either control was 2.12% with three prompts and 2.75% with five. [Round 57 baseline](stream-gaps-round57.md)

## Reasoning and visible answer timing

A separate retrospective on the same 36 selected boots distinguishes reasoning deltas from visible answer text. The cold arrivals were triggered after the 32nd nonempty delta. On this fixed edit, all 27 loaded warm streams were still emitting reasoning during their longest gap in the arrival window. Every cold client had finished before the first visible answer text arrived. This fixture measures how continuously the model streams its reasoning under load. A client that hides reasoning waits for the first visible text shown below. [Phase-aware Pi benchmark](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/benchmarks/pi-coding-bench/src/metrics.ts)

| Cold peers | Median seconds from warm request start to first visible text, disabled / enabled / disabled |
|---:|---:|
| 0 | 3.750 / 3.749 / 3.750 |
| 1 | 6.433 / 6.460 / 6.500 |
| 3 | 11.755 / 11.817 / 11.799 |
| 5 | 17.080 / 17.066 / 17.084 |

The five-peer gain in reasoning continuity coincided with a 14–18 ms difference in median time to first visible text. A distinct fixture that introduces cold peers after visible text starts would measure interruptions while users read the answer. The native captures provide total completion-token usage and per-channel event times. The summary reports stream events and durations for each channel. Run `python3 tools/stream_phases.py <trial>/wave/observation` against an audited capture to reproduce its row. For the complete JSON, pass `--round58-archive <round58-mixed-prefill-continuation-20261203>` to the same script. [Per-boot measurements](../results/agents/round58-stream-phases.json) · [Reader](../../tools/stream_phases.py)

## Excluded five-prompt comparison

The original fixture 9 comparison failed both solo cold-prime timing checks. The prime decoded at 249.8 tok/s with the flag on and 281.1 tok/s in both controls. A separate 30 ms NVML sampler recorded four appearances of a RustDesk compute process on GPU 1 between 14:04:13.368 and 14:04:14.202 UTC. RustDesk logged four hardware codec checks during those intervals. The regular two-second polls fell on either side. From 2.811609 to 3.645000 seconds after the first prime output on each boot, the prime emitted 287 / 38 / 272 nonempty deltas. The five-prompt wave began after the last foreign observation. The complete triplicate is retained as excluded evidence.

The replacement repeated all three boots outside the hourly probe, with the same client and thresholds. A separate sampler covered both GPUs from before the prime through the final response. The replacement’s cold prime took 7.591 / 7.588 / 7.617 seconds and the longest stream pause was 6.443 / 1.317 / 6.461 seconds. This replacement is included as the third five-prompt fixture in the table.

## Low load and release decision

All three solo fixtures and two of the three fixtures with one cold prompt passed. On the final single-prompt fixture the three boots executed four prefill steps and 190 decode steps, with zero bounded turns or deferred steps. All three responses on every boot matched on request, visible output, reasoning, finish and token counts. The common post-arrival window lasted 2.967978 seconds. The warm request delivered 37 / 35 / 35 nonempty deltas, or 12.466 / 11.793 / 11.793 deltas/s. Enabled was 5.41% below the opening control and equal to the closing control. The floor allowed a 3% reduction. The whole wave took 7.814 / 7.861 / 7.848 seconds. Over the full warm stream the decode rates were 193.15 / 192.08 / 192.30 tok/s. Every other time, rate and output comparison passed.

In total, 11 of 12 selected triplicates passed. All 153 selected stream observations matched their corresponding Round 57 outputs and their same-image controls. The private evidence retains the 36 selected boots and the three excluded boots. Thirty continuation boots used the fast two-GPU ownership recorder, whose longest adjacent sample interval was 40.37 ms. The first six selected boots used the original watchdog. The live Pi, six-client throughput and ten-boot release suite were conditional on all 12 comparisons passing. There is no release throughput or quality measurement for this build. [Per-fixture timing, outputs and decisions](../results/agents/round58-mixed-prefill.json)

## Six fresh boots on the low-load timing miss

The follow-up fixed the failed fixture in advance, reversed the order of the flag on a second triplicate, and retained all six boots. Each comparison used the shortest fully observed arrival window among the three corresponding boots. The original 3% floor and release decision remained in force.

| Boot order | Nonempty warm-stream deltas | Enabled/disabled rate ratios (earlier / later comparison) |
|---|---:|---:|
| Disabled / enabled / disabled | 35 / 35 / 37 | 1.000 / 0.946 |
| Enabled / disabled / enabled | 35 / 35 / 35 | 1.000 / 1.000 |

Three of the four switch comparisons were equal. In chronological order the three disabled boots yielded 35 / 37 / 35 updates in their shared window, and the enabled boots yielded 35 / 35 / 35. The middle disabled observation was higher than both neighbors. Neither same-setting middle observation crossed the specified lower bound. The predeclared classification is **inconclusive**. Whole-wave times across the six boots ranged from 7.809 to 7.829 seconds, and full warm-stream decode ranged from 192.76 to 193.30 tok/s. All six executed identical native work and matched the original outputs. [Calibration measurements](../results/agents/round58-low-load-calibration.json)
