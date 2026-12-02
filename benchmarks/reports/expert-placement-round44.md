# Round 44 expert placement on the round 43 image

Round 43 remains the production checkpoint. The 2% essay plan saved time on warm essays. Once priming was included, its lead over the faster adjacent control was 1.14 s. A third production boot finished the same workload 2.15 s faster than the 2% plan. Changing the scoring formula on coding data alone also finished within the production range. [Frozen routing replay](revisit-round43.md) · [Measured requests, hashes and counters](../results/decode/round44-placement.json)

## Timing

Five fresh boots used the deployed image and settings, an empty private prefix directory per boot, two RTX PRO 6000 GPUs at 600 W and 1 GiB expert headroom per GPU. Async scratch and async peer prefill were off. All five pinned 5,219 and 5,241 full experts on local GPUs 0 and 1. The 2% plan changed 448 placements. Normalizing the coding data with zero essay weight changed 70.

| Boot order and plan | Six coding clients, shared tok/s | Cold 401k prime, s | Six essay waves, s | Prime + essays, s | Total including coding, s |
|---|---:|---:|---:|---:|---:|
| Production A | 545.87 | 199.73 | 184.82 | 384.55 | 508.92 |
| 2% essay | 541.75 | 202.38 | 175.57 | 377.95 | 502.30 |
| Production B | 543.52 | 199.55 | 179.53 | 379.09 | 503.13 |
| Normalized coding only | 544.91 | 201.03 | 177.78 | 378.81 | 502.66 |
| Production C | 543.76 | 199.73 | 176.06 | 375.79 | 500.41 |

Total including coding also counts the six measured structured-edit waves and the first repository coding wave. The initial warm-up and the separate visible-code check are excluded. The 2% plan spent 2.65–2.83 s more priming than its adjacent controls, then saved 3.97–9.25 s over the six essay waves. The last production boot came within 0.49 s of the candidate on the warm waves. Initial coding throughput with the 2% plan was below all three controls. The first six repository requests after the essays took 24.04 s with the 2% plan, inside the production range of 23.88–24.71 s.

The coding figure is the median aggregate shared tok/s across six measured six-client waves after a warm-up. Each client generated 1,500 tokens from its 25,625-token edit prompt. For the 401k workload we sum client wall times for the six-client cold prime after coding and the six ensuing essay waves. Time between calls is excluded. Each wave includes time to first output. The seven essay topics and six fixed context seeds were held out from the fit. The server logs confirm zero prefix reuse on all six cold primes in every arm. Boot time and the initial coding waves are recorded separately. [Edit client](../../tools/edit_scaling.py) · [Held-out workloads](../../tools/placement_bench.py)

## Output and stability

All 42 structured edit responses per arm, including warm-up, matched the first production boot in prompt identity, token usage, visible output and reasoning. The six cold prime responses and the six immediate repository responses also matched across all five arms. Every request finished and no timed arm recorded a GPU fault, OOM termination or container restart. At 1 GiB configured headroom, the production boots logged 15, 14 and 14 allocation retries, all for pooled scratch. The 2% plan logged 23 pooled-scratch retries and one kernel-scratch retry. All recovered. The normalized coding-only arm recovered from 14 pooled-scratch retries.

The 36 greedy essays produced 28,371–28,508 tokens per arm. Between 29 and 32 essays per arm reached the 800-token cap. The 2% plan and production C each produced 28,484 tokens. The three production boots agreed on 27 of 36 responses. Each candidate differed on two of those 27. Each matched an observed production output on 34 of 36 in total. The two production runs bracketing the 2% trial themselves differed on nine essays. Both adjacent controls and the candidate restored the same prefix length for the four requests in which the candidate differed from production A. Snapshot contents and per-step batch composition were not captured. Exact essay output parity and the cause of the variation remain unresolved.

The first requests after the essays asked for regression tests in six files from two pinned repositories. All six requests on every timed boot spent the full 768-token allowance on reasoning and returned empty visible content. This probe measures the transition to coding and checks reasoning hashes. A separate six-client check disabled reasoning and allowed 3,072 output tokens. It required a normal stop, visible source, the named function and a language-specific test marker. These checks establish output shape and identity. The generated tests were not compiled or executed. The instrumented runs passed these checks on 6/6 production responses and 6/6 candidate responses. Their token usage and hashes matched on 6/6. The supplemental probe also returned the same six visible answers and token counts on the timed production B, normalized and production C arms. It was added after production A. Its first timed 2% attempt stopped in the local client before sending any requests.

## Expert transfers

A separate instrumented build ran each plan once using the same request sequence. We sampled the counters while the server was idle before and after each wave. Local device 0 maps to host GPU 1 and local device 1 to host GPU 2. The slot counter includes new full or rank slots and submitted promotions. The cold-staging counter counts expert entries submitted to the temporary ring during prompt processing. Entries can recur. Transfer bytes and GPU stall time were not measured. [Counter implementation](https://github.com/theogravity/custom-deepseek-4.1-flash-inference-engine/commit/240c278ddc54e0b14fab6a8d7375adf1caafe780)

| Workload and counter | Production, host GPU 1 / 2 | 2% plan, host GPU 1 / 2 | Change across both GPUs |
|---|---:|---:|---:|
| Seven structured editing waves, slot fills | 2,446 / 3,554 | 2,856 / 4,039 | +14.9% |
| Cold 401k prime, cold experts staged | 70,985 / 76,234 | 84,306 / 86,783 | +16.2% |
| Six warm essay waves, slot fills | 22,940 / 50,101 | 21,678 / 42,573 | -12.0% |
| Six warm essay waves, cold experts staged | 7,877 / 8,428 | 8,501 / 8,878 | +6.6% |
| Immediate repository requests, slot fills | 5,623 / 17,451 | 5,874 / 16,594 | -2.6% |
| Completed code requests, slot fills | 2,956 / 8,581 | 3,125 / 8,232 | -1.6% |

Across the two GPUs, the diagnostic runs recorded 73,041 warm essay slot fills with production placement and 64,251 with the 2% plan. Cold priming required 147,219 and 171,089 staging submissions, respectively. The diagnostic boots matched on 34 of 36 essay outputs and generated 28,455 and 28,431 tokens, respectively. Compared with the corresponding timed boots (production A and 2%), 35 and 33 of the 36 essays matched. The counters describe these two request sequences. Differences in generated tokens and batching limit how much of the 12.0% reduction can be attributed to placement alone. The five runs on the release image measure the net effect on client time. [Per-wave counters, startup calibration and request hashes](../results/decode/round44-placement.json)

The round 43 service was restored with its production prefix tier and 1 GiB headroom. The native endpoint and the LiteLLM route each returned the requested answer. The running image matches the existing latest tag. [Service verification](../results/decode/round44-placement.json)

## Reproduction

Use the production Compose definition and a separate empty prefix directory for each arm. Set `BENCH_URL` to the isolated server URL and provide its key through `DSV41_API_KEY` or `API_KEY`. Run the workloads in order. The setup repository supplied with the second and third commands must contain revision `d36fc68`.

```sh
python3 tools/edit_scaling.py --base "$BENCH_URL" --clients 6 --waves 7 --vary 7
python3 tools/placement_bench.py --base "$BENCH_URL" --setup-repo "$SETUP_REPO" --seed 441203
python3 tools/placement_bench.py --base "$BENCH_URL" --setup-repo "$SETUP_REPO" --visible-code-only
```

The baseline uses the release’s `plans/cold-local.json`. For the other two arms, extract the exact assignments below and mount the selected file as `DS4_COLD_PLAN` before boot.

```sh
jq '{cold: .plans.two_pct_essay.cold}' benchmarks/results/decode/expert-placement-replay-20261202.json > /tmp/cold-2pct.json
jq '.normalized_coding_only_plan' benchmarks/results/decode/round44-placement.json > /tmp/cold-normalized.json
```

The normalized coding-only plan ranks by 50 times each expert’s share of coding decode routes plus its share of coding prompt routes. Ties use layer and expert ID. The 2,461 and 2,439 lowest scores go to the cold set on the respective local GPUs using the production owner split. [Histograms and frozen 2% assignments](../results/decode/expert-placement-replay-20261202.json)
