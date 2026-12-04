# Round 67. Protecting MoE kernel-scratch growth

Round 66 checked new large runtime scratch buffers. A traced replay of the second 100k retrieval also allocated 828.24 MiB in the MoE kernel-scratch path on GPU 2 and left 439.25 MiB free. A separate untraced run stopped at 255.25 MiB during the same retrieval. The untraced call site is unknown. [Round 66 release and diagnostic](plain-scratch-round66.md)

The isolated Round 67 branch adds a separate `DS4_KERNEL_SCRATCH_PREFLIGHT` switch. Before the first allocation and any retry, it checks for the requested bytes plus the 512 MiB reserve. The check applies to kernel-scratch growth of at least 64 MiB. The recovery path retains expert pointers acquired for the current group and pinned slots. Review found and corrected a case where the first implementation could overlook returned idle peer-index storage. The release build passed 123 host tests and two native allocation checks. The image uses source `3912cff03b401b2dbe0169ad5ea2394c75761603`, a direct child of the Round 66 candidate.

## Same request, same allocation size

Both traced boots ran the same 364 quality requests before the same two 100k-token retrievals. All case scores and output-token counts matched. The first retrieval returned the expected passphrase. The second completed with the same empty answer, an allowed exception on this specific case. R67 witnessed 24 kernel-scratch checks, and all 366 admissions drained.

| GPU 2 on the second retrieval | Round 66 | Round 67 |
|---|---:|---:|
| Kernel-scratch allocation | 828.24 MiB | 828.24 MiB |
| CUDA free memory when the new check first ran | — | 1,045.25 MiB |
| Independent free memory immediately before allocation | 1,269.25 MiB | 1,861.25 MiB |
| Independent free memory immediately after allocation | 439.25 MiB | 1,031.25 MiB |

The Round 67 preflight took 3.252 ms and included one drain of queued GPU work. The subsequent check found enough free memory for the allocation and reserve. It required zero explicit idle-buffer frees and zero expert-slot evictions at that check. Across the full Round 67 run, the watchdog recorded at least 519.25 / 457.25 MiB on GPUs 1 / 2. Both native and proxy requests passed after restoring Round 60. The 592 MiB difference above applies to this allocation on these two traced runs.

## Full trace-off quality

On a fresh boot with allocation tracing disabled, Round 67 completed all 379 admissions with zero GPU faults, watchdog stops, or process restarts. It scored 197/200 on GSM8K and 159/164 on HumanEval. Across five retrieval depths, it scored 4/5 at 100k tokens, 5/5 at 400k, and 5/5 at 100k with the 2k output budget. The single empty answer at 100k/30% matches the historical release exception. Minimum sampled free memory was 421.25 / 491.25 MiB on GPUs 1 / 2. The original Round 60 container then completed fresh native and proxy checks.

## Matched warm decode

Each fresh boot loaded the same immutable prefix-cache seed, then served three six-client long-context waves and seven six-client coding waves. All 60 output fingerprints and the prefix-token reuse in every wave matched both Round 60 controls. The coding median uses the last six waves. Every workload ran with allocation tracing off. The rate gate allowed at most a 3% loss against each control on each metric.

| Median throughput (tok/s) | Round 60 before | Round 67 | Round 60 after |
|---|---:|---:|---:|
| Six-client long decode | 207.1 | 215.0 | 214.7 |
| Six-client coding, shared output window | 518.32 | 530.41 | 522.08 |
| Six-client coding, upstream rate | 529.16 | 533.33 | 528.83 |

Round 67 passed all six rate comparisons. Shared coding was 2.33% and 1.59% faster than the opening and closing controls. For long decode, the controls differed by 7.6 tok/s and the candidate was 0.3 tok/s above the closing control. Each boot drained all 60 requests and the restored production service answered fresh native and proxy requests.

## Cold burst after two essays

The fresh Round 67 server completed all 68 requests. Six concurrent 101k prompts primed in 47.57 s. Median six-client long decode was 217.6 tok/s, and median coding throughput was 515.53 tok/s over the shared output window and 520.96 tok/s upstream. All recorded outputs matched the historical fixture. Minimum sampled free memory was 519.25 / 473.25 MiB on GPUs 1 / 2. Round 60 previously reached 69.25 MiB on GPU 2 before producing a cold prime time. A separate Round 66 run completed the workload with a 47.66 s cold prime. [Round 66 cold workload and Round 60 control](plain-scratch-round66.md)

## Context and six-client capacity

On a separate fresh boot, the 266,190-token and 520,362-token prompts returned all expected receipt strings in 21.338 s and 29.871 s. Six cold clients then each submitted 403,994 input tokens and received 128 output tokens. All six were observed resident and decoding together, with zero prefix reuse, rotations or resumes. The six-client wave finished in 201.72 s. The watchdog recorded at least 533.25 / 1,005.25 MiB free on GPUs 1 / 2 across the eight requests.

## Live Pi edit with five cold peers

Pi completed the `flags.go` edit in 68.30 s through its actual CLI. It made seven tool turns before answering on turn eight, and both held-out Go tests passed. Five 24,640-token cold requests arrived at the 32nd visible update with zero prefix reuse. All five overlapped the warm edit. Median / worst cold time to first output was 15.67 / 15.95 s. The longest visible pause through the last cold completion was 1.545 s. The engine drained all 13 admissions, with at least 469.25 / 517.25 MiB sampled free. The coding trajectory was measured on the candidate only.

## Six-client mixed-context workload

A fresh server primed six ~101k prompts after two essays in 46.33 s. Three 100k decode waves measured 206.9, 212.5 and 215.6 tok/s aggregate. Six ~400k prompts then primed in 199.45 s, and the mixed 400k decode wave measured 196.6 tok/s. All 36 admissions completed, with no request errors or GPU Xids.

The essay stage produced 405 and 422 tokens in its two standalone samples. The six-client 100k essay workload measured 214.4 tok/s aggregate and drained all 14 admissions.

## Ten-boot release qualification

All ten independent trace-off candidate boots completed, drained their requests, restored the production routes and reported zero GPU Xids. The 379-request quality boot scored 197/200 on GSM8K and 159/164 on HumanEval. Retrieval scored 4/5 at 100k with the established empty answer at 30% depth, 5/5 at 100k with a 2k output budget and 5/5 at every tested 400k depth. Five fresh ~196k prompts completed with a median 15.274 s time to first token and zero prefix reuse. A 504,930-token prompt returned its receipt in 43.642 s.

The final boot measured C1/C4/C6 shared coding decode at **318.9 / 540.3 / 547.5 tok/s** across four measured waves per concurrency, with all expected output hashes and terminal streams. The complete release grader reported no artifact errors. The full results and sealed receipt hashes are in [the machine-readable report](../results/agents/round67-kernel-scratch.json).

## Production selection

After all trace, quality, matched warm, cold, capacity, live Pi and release gates passed, production switched to `ds4-flash-rs:tp2-round67-20261204` and `ds4-flash-rs:latest`, source `3912cff03b401b2dbe0169ad5ea2394c75761603`, image `sha256:95d18d37ed6bb15607f9afd7b85e18d92f65f383e5a4df216172bb8cdf2e61d3`. Fresh authenticated native and LiteLLM checks each reached the engine. The cutover recorded zero new GPU Xids. Round 60 remains the named rollback image.
