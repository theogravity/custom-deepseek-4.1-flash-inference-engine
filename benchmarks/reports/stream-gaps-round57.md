# Round 57. Streaming stalls during concurrent cold prefill

Round 43's scheduler admits jobs into six resident slots. If several sessions are prefilling when another is ready to decode, the model can process one physical prefill step for each prompt before it returns output to the streaming decoder. We measured the impact at the HTTP stream on the released image and production settings.

Each wave started on a fresh server with an empty prefix tier. We primed a fixed 25,625-token code edit. Its measured repeat restored 25,600 input tokens. Immediately after its 32nd nonempty generated output event we injected zero, one, three or five independent cold requests. Each cold request had 24,640 rendered input tokens and could generate up to 16 output tokens. These prompts had distinct prefixes and restored zero tokens. We rotated load order across three repeats and kept the raw event timestamps and complete response fingerprints.

The interval between two nonempty stream events is what the client experienced. As admission proceeds, the server sends each cold client an empty assistant-role event. That marker distinguishes a client waiting to be admitted from a decoder already sharing the server with an admitted cold prompt. We also sampled native occupancy and checked whether the cold requests and streaming decoder actually overlapped. A stream can emit several deltas during one speculative decoding step. These measurements describe wall time between delivered events.

A solo sentinel can finish before a long loaded interval ends. Comparisons using the solo trace stop at its last measured event. The packet marks those windows as censored. All one-peer windows had full same-repeat solo coverage. At three and five peers, the solo stream ended before the last cold client received its first output or completed. Whole-stream p95, the longest observed gap, time to each cold client's first output and the complete wave duration remain independently observable.

## Results

All 12 fresh boots completed. In all nine loaded waves, native maximum occupancy reached the requested cold count plus the streaming edit. We also observed all the cold prompts prefilling while the sentinel was decoding. Its generated response matched its own prime on every boot.

| Cold prompts | Maximum gap on the edit, median (range) | Whole-edit p95 gap, median | Slowest cold time to first output, median | Whole wave, median |
|---:|---:|---:|---:|---:|
| 0 | 0.099 s (0.098–0.100) | 24.64 ms | — | 5.05 s |
| 1 | 1.315 s (1.311–1.316) | 24.89 ms | 2.79 s | 7.76 s |
| 3 | 3.870 s (3.864–3.877) | 24.87 ms | 8.04 s | 13.06 s |
| 5 | 6.439 s (6.429–6.447) | 24.93 ms | 13.32 s | 18.45 s |

The table uses one observation per repeat, then the median across three repeats. Each extra simultaneous cold prompt added roughly 1.28 s to the longest pause on this workload. The edit returned 1,500 output tokens, so a handful of long gaps had little effect on the stream-wide p95. Reporting only p95 or an aggregate decoding rate would miss the interruption the active client experienced.

This measurement supports testing a scheduler change which limits competing prefill work per turn while a decoder is ready. A single cold prefill still takes roughly 1.3 s at this chunk size. Any improvement with several cold clients must also be evaluated against their own time to first output and completion, end-to-end wave time and output equality. The private archive is `~/.cache/ds4-flash-rs/profiles/round57-stream-gaps-20261203/`. Round 43 remains the qualified release. [Per-wave measurements](../results/agents/round57-stream-gaps.json)
