# Round 56 follow-up. Testing 1.5 GiB of expert headroom

At 2 GiB, Round 56's smaller scratch checks passed the frozen and live memory tests. Six-client long-context decode missed the 3% allowance against the closing Round 43 control by 0.208 tok/s. This follow-up lowers expert headroom to 1,536 MiB with the same image and 64 MiB scratch cutoff. The 512 MiB difference gives the expert cache more room and leaves less free memory available for a burst. Both consequences need measurement. [Round 56](scratch-threshold-round56.md)

All six frozen arms used plain scratch, stream-ordered expert slots, a 512 MiB scratch margin, a native prefix wait of up to 10 s and disabled foreground prefix discovery. The tests used the two 600 W RTX PRO 6000 inference cards, separate production and candidate containers and a fresh private prefix tier per run. Round 43 uses 1 GiB expert headroom and serves as the throughput control.

## Frozen ordinary edits

All 14 requests completed on each fresh 2 GiB / 1.5 GiB / 2 GiB boot. Each candidate output matched both controls and the corresponding output from the previous round. All 14 admissions bypassed prefix waiting and reused zero tokens. Every arm recorded zero allocation failures or retries. On host GPU 1 the smallest CUDA free-memory reading immediately after a successful allocation in the newly protected size range was 513.25 MiB at 1.5 GiB headroom. The external watchdog minima, on GPUs 1 / 2, were 1,102 / 2,030 MiB, 726 / 1,518 MiB and 1,142 / 2,034 MiB.

## Frozen shared-reference edits

| 27 requests per fresh boot | 2 GiB before | 1.5 GiB | 2 GiB after |
|---|---:|---:|---:|
| Responses identical to original live capture | 19 | **26** | 25 |
| Successful initial 64–<256 MiB allocations across GPUs during observation | 500 | **753** | 616 |
| First-allocation OOMs and retries | 0 | **0** | 0 |
| External watchdog low, host GPUs 1 / 2 (MiB) | 520 / 1,326 | **502 / 1,496** | 544 / 2,006 |

All six ordinary and reference boots restored the original healthy Round 43 container with successful native and proxy checks. None stopped on a memory guard or recorded a kernel Xid. For the 1.5 GiB shared-reference workload the minimum free memory immediately after an initially successful allocation in the newly protected range was 511.25 MiB on GPU 1 and 711.25 MiB on GPU 2.

The two fresh controls agreed on 21 of 27 responses. The treatment matched the opening control on 20 and the closing control on 26. The acceptance rule required each treatment response to reproduce at least one of the two fresh controls. Only request 26 failed that comparison. This was the tenth flag-parser turn, with a fixed 71,796-token input. Both controls emitted the same 84-token response. The treatment emitted 79 tokens and reproduced the original live response captured at 2 GiB. Visible content was empty in all three, and tool name, tool arguments and finish reason matched. The reasoning digest and completion count differed.

## Replaying the evidence for request 26

Across the original Round 52 live capture, the three Round 56 frozen runs and all three Round 56b frozen runs, native logs recorded 61,440 rows restored from RAM and 10,356 rows prefilled for this request. The exact target and drafter files for that prefix had identical payload digests in all seven caches. Both the original 2 GiB live run and the 1.5 GiB replay emitted 79 tokens. Neither had a concurrent decoder in the sampled request-26 prefill window. All five 2 GiB frozen replays emitted 84 tokens and each had overlapping work. In the fresh controls the sampled prefill had two and one other decoders respectively.

In the 1.5 GiB replay the previous request finished 20 ms after request 26 arrived, just before its restore. In the closing 2 GiB replay it finished about 1.68 s after arrival. This explains how identical fixed HTTP offsets can expose different model batches. The stage traces and final saved bytes do not identify the exact token-verification batch or first divergent target score. A controlled comparison could seed the verified prefix, run request 26 alone at each headroom and repeat with the same peer held at a fixed decode position. [Request-level state and timing receipts](../results/agents/round56b-request26.json)

## Decision

The 1.5 GiB configuration passed both frozen memory comparisons and missed the full-response reproducibility gate on a single reasoning sequence. Its live grading, trace-off throughput, direct cold-sibling latency and ten-boot release gates did not run. The experiment therefore supplies no measured long-decode speed or deployment gain for this profile. Round 43 remains the default. The private workstation archive at `~/.cache/ds4-flash-rs/profiles/round56b-headroom-20261203/` contains the frozen streams, observation windows, configuration and restoration evidence. [Measurements](../results/agents/round56b-headroom.json) · [2 GiB outcome](scratch-threshold-round56.md)
