# Round 59. Checking the one-peer scheduler cost

Round 59 passed the prespecified one-peer noninferiority test on fixture 11. Across 12 chronological triplicates and 36 fresh candidate-container boots, the geometric mean enabled / disabled rate ratio was **0.997719** and the one-sided 95% lower bound was **0.976262** against a 0.970000 floor. The earlier and later adjacent-pair rate ratios were **1.000000 / 0.995349**. Every prespecified gate passed. Round 59 cleared the one-peer prerequisite for the separate release qualification. At that point the qualified default was Round 43. [Production decision](round60-production-profile.md)

## Same-image fixture

The trial compares fresh boots of the Round 43-derived Round 58 candidate image and binary at scheduler revision `2a4f179`. The only experimental switch was `DS4_MIXED_PREFILL_TURNS` (disabled `0`, enabled `1`). Round 57 fixture 11 (repeat 2) first sent a 25,625-token cold prime, then a warm edit with the same body and 25,600 restored tokens. After the 32nd nonempty warm output delta, the client sent one independent 24,640-token cold peer with zero restored tokens. The prime and warm edit each generated 1,500 completion tokens, and the cold peer generated 16. Each verified stream finished with the same `length` stop reason as the frozen reference.

The run covered 18 disabled and 18 enabled boots in six disabled / enabled / disabled and six enabled / disabled / enabled triplicates, alternating in chronological order. Each boot reached two simultaneous logical sessions, submitted four prefill and 190 decode steps, and recorded zero bounded mixed turns and zero deferred prefill steps. All 108 prime, warm and cold streams matched the frozen fixture fingerprints. Each verified boot shut the candidate down cleanly and restored the original Round 43 container. The archive checks its identity, health and authenticated native and proxy responses. The fast ownership guard recorded 17,914 sweeps across both inference GPUs. The largest time spanning two adjacent sweeps was 39.453 ms. The minimum free memory recorded by the native guard was 1666.00 MiB on GPU 1 and 4812.00 MiB on GPU 2.

Round 58’s original disabled / enabled / disabled block recorded 37 / 35 / 35 nonempty warm-stream deltas in 2.967978 seconds. Enabled delivered 94.59% of the opening control’s rate and matched the closing control. All three streams matched on each boot. Both intervention counters were zero. Six subsequent boots on the same fixture yielded 35 / 35 / 37 followed by 35 / 35 / 35 in opposite orders. The prespecified follow-up was inconclusive. Five historical disabled boots set the study size. Their counts were 35 / 35 / 35 / 37 / 35 in a shared 2.963867100-second planning window. The new analysis uses timing from Round 59 alone. [Round 58 comparison and calibration](mixed-prefill-round58.md#low-load-and-release-decision)

## Streaming rate during cold arrivals

The comparison window starts at each arm’s actual cold HTTP send. Each block uses the shortest send-to-DONE duration among its three arms and counts the warm stream’s nonempty generated deltas with both boundaries inclusive. A delta can include multiple tokens. Each triplicate contributes one log contrast, formed from the mean enabled rate divided by the mean disabled rate. The one-sided Student-t bound uses 11 degrees of freedom and assumes approximately independent block effects. Alternating places the enabled setting in each position in six blocks. Time drift can still affect ordered boots.

| Block | Switch order | Common window (s) | Nonempty deltas in order | Enabled / disabled mean rate |
|---:|---|---:|---:|---:|
| 1 | OFF / ON / OFF | 2.962129061 | 35 / 35 / 37 | 0.972222 |
| 2 | ON / OFF / ON | 2.965569168 | 35 / 37 / 35 | 0.945946 |
| 3 | OFF / ON / OFF | 2.964534310 | 35 / 37 / 35 | 1.057143 |
| 4 | ON / OFF / ON | 2.964454884 | 35 / 35 / 37 | 1.028571 |
| 5 | OFF / ON / OFF | 2.968514054 | 35 / 37 / 35 | 1.057143 |
| 6 | ON / OFF / ON | 2.961688767 | 35 / 37 / 35 | 0.945946 |
| 7 | OFF / ON / OFF | 2.966772293 | 35 / 35 / 37 | 0.972222 |
| 8 | ON / OFF / ON | 2.966560962 | 37 / 35 / 35 | 1.028571 |
| 9 | OFF / ON / OFF | 2.969420216 | 37 / 35 / 37 | 0.945946 |
| 10 | ON / OFF / ON | 2.967578267 | 35 / 35 / 37 | 1.028571 |
| 11 | OFF / ON / OFF | 2.962746598 | 35 / 35 / 35 | 1.000000 |
| 12 | ON / OFF / ON | 2.959122368 | 35 / 35 / 35 | 1.000000 |

The log ratios had a mean of -0.002283248, a sample standard deviation of 0.041936613 and a standard error of 0.012106057. The geometric means were 0.999871 for disabled / enabled / disabled and 0.995572 for enabled / disabled / enabled.

## Adjacent comparisons and timing

The earlier series pairs positions 1 and 2 in each block. The later series pairs positions 2 and 3. Both orient the ratio as enabled / disabled. The middle arms contribute to both consistency checks. The earlier pairs pooled 426 enabled and 426 disabled deltas per 35.579090948 seconds observed in each setting. The later pairs pooled 428 enabled and 430 disabled deltas per 35.579090948 seconds observed in each setting.

The table reports pooled rates from summed counts or tokens and durations, and mean per-arm time in seconds for cost and gap measures. The latter ratios divide the summed enabled times by the summed disabled times. The single cold peer’s median and worst TTFT coincide. The prime decode count excludes the first token and uses the time from first output to DONE.

| Measure | Earlier enabled / disabled | Earlier ratio | Later enabled / disabled | Later ratio | Gate |
|---|---:|---:|---:|---:|---:|
| Warm nonempty deltas during the common arrival window (deltas/s) | 11.973 / 11.973 | 1.000000 | 12.030 / 12.086 | 0.995349 | ≥0.97 |
| Cold-prime wall time (s) | 7.572 / 7.591 | 0.997435 | 7.570 / 7.577 | 0.999102 | ≤1.03 |
| Warm edit and cold peer wall time (s) | 7.835 / 7.832 | 1.000413 | 7.830 / 7.829 | 1.000117 | ≤1.03 |
| Median and worst cold TTFT (s) | 2.779 / 2.779 | 1.000103 | 2.777 / 2.777 | 1.000196 | ≤1.03 |
| Trigger to first cold output (s) | 2.779 / 2.779 | 1.000100 | 2.777 / 2.777 | 1.000194 | ≤1.03 |
| Trigger to cold DONE (s) | 2.971 / 2.969 | 1.000599 | 2.968 / 2.968 | 1.000059 | ≤1.03 |
| Cold-prime decode rate (tok/s) | 275.189 / 274.211 | 1.003563 | 275.299 / 274.905 | 1.001431 | ≥0.97 |
| Longest warm-stream gap through cold first output (s) | 1.312 / 1.312 | 1.000065 | 1.311 / 1.312 | 0.999789 | ≤1.03 |
| Longest warm-stream gap through cold DONE (s) | 1.312 / 1.312 | 1.000065 | 1.311 / 1.312 | 0.999789 | ≤1.03 |

The following mode medians describe the additional timing observations across all boots. Admission proxy measures client request start to the first role event.

| Measure | Disabled | Enabled |
|---|---:|---:|
| Cold-prime TTFT (s) | 2.124 | 2.124 |
| Warm edit TTFT (ms) | 53.206 | 53.120 |
| Warm rate before cold arrivals (deltas/s) | 167.985 | 169.331 |
| Whole warm-stream decode rate (tok/s) | 192.688 | 192.637 |
| Longest warm gap after trigger (s) | 1.312 | 1.312 |
| Warm whole-stream p95 gap (ms) | 25.266 | 25.342 |
| Cold request admission proxy (ms) | 43.924 | 44.033 |
| Cold role event to first generated output (ms) | 2734.313 | 2733.255 |
| Cold peer decode rate (tok/s) | 78.758 | 78.782 |

## Retained evidence

The archived method replayed the raw SSE, scheduler counters, both GPU-ownership guards, and restoration records in a read-only filesystem and network-isolated namespace. It also replayed the two retained Round 58 dependencies. Reproduction from the durable archive produced the exact published bytes. Block times and stream timings in the public file are relative. The matching fingerprints cover each request body, visible content, reasoning, stop reason and full token usage. [Public timing and fingerprint receipt](../results/agents/round59-one-peer-paired.json)

- Private archive manifest SHA-256 `53d6e99e6b76baa6c31bb86e5e87ea043f1476394c9c9e94cbe032fc335e4d84`
- Public receipt SHA-256 `3b10dac7330e4264fe8af0201e0c3ed3c615382142d273ae43107efa70e5e193`
