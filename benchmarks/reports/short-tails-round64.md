# Round 64. Scheduling the last cold-prefill chunks together

Round 64 gives all ready prefills a turn together when each has 1–128 input tokens left and another request is decoding. The five-peer development fixture has 64 tokens left per peer after two chunks of 12,288. The candidate grouped these five tails exactly once during the observed cold window. Its counter rose between samples at 13.082 and 13.132 s after the first cold send.

## Comparison

Each arm started a fresh service with empty prefix storage on the same two inference GPUs. At visible update 32 of a warm edit, five 24,640-token cold requests arrived. The disabled and production arms used the deployed Round 60 executable. The treatment used the Round 64 build with both mixed-prefill turns and short-tail grouping enabled. The plain allocator, expert budgets, six resident sessions and 600 W limits matched production. Two Pi diagnostic boots ran between scheduler arms, each on separate prefix storage. The operator restored and checked the native and proxy routes after every arm.

The acceptance rule required retaining the production pause within 3%, reducing cold completion time against both production controls, and bringing the six cost measures, including last cold completion, within 3% of each disabled control. The original visible-gap and decode-rate checks also applied. Time to the last cold completion starts at the release trigger. The first-output spread measures the interval between the first and fifth cold clients’ first outputs.

| Arm in run order | Longest visible pause | Cold first-output spread | Last cold completion | Whole wave |
|---|---:|---:|---:|---:|
| Disabled, opening | 6.451 s | 0.407 ms | 13.716 s | 18.507 s |
| Production, opening | 1.319 s | 534.658 ms | 14.509 s | 18.559 s |
| Round 64 | 1.321 s | 0.395 ms | 14.129 s | 18.518 s |
| Production, closing | 1.318 s | 531.903 ms | 14.488 s | 18.530 s |
| Disabled, closing | 6.448 s | 0.502 ms | 13.726 s | 18.521 s |

All 35 response streams matched their frozen reference fingerprints, including the prime, warm edit and five cold completions on each boot. Each arm scheduled 16 prefill and 215 decode steps in the measured wave. The production scheduler took 14 bounded mixed steps, while Round 64 recorded 10 bounded mixed steps and one grouped short-tail turn. Both visible windows covered the cold intervention. The initial disabled boot has a verified drain, server log, original-container restoration and fresh route checks. Its collector predates the separate candidate exit-state receipt available for the four later boots.

## Decision

Round 64 shortened the last cold completion by **2.48–2.62% against the deployed scheduler**. The visible pause grew by less than 3 ms. Against the disabled controls, the last completion took **3.0102% and 2.9352% longer**. The opening cutoff was 14.1275 s, which the candidate exceeded by 1.40 ms. It cleared the closing cutoff by 8.90 ms and met every other comparison. That puts the result on the boundary in this one fixture. Round 60 remains the production default.

Grouping the short tails removed the half-second spread in cold first outputs. Against disabled scheduling, the last first output still arrived 215–241 ms later. From that output to the last completion, Round 64 took 560 ms versus 372–389 ms on disabled controls. Those two intervals locate the remaining cost for a follow-up trace. The three-peer, held-out and release suites did not run for this candidate. [Per-arm measurements and comparisons](../results/agents/round64-short-tails.json)

The private archive `round64-production-bracket-20261204` contains the raw streams, guard and restoration receipts, and an offline comparison reader. Its manifest SHA-256 is `13327ee242125446b9b1cbe4fa0d096d44e739f96071f53c04aaa8e84e91a2ac`.
