# Round 66. Checking physical memory before plain scratch allocations

The six-request Pi replay completed at the production settings of 1 GiB expert headroom, an 80 GiB expert cache and ordinary scratch allocation. On the same inputs the deployed Round 60 image previously crossed the 256 MiB guard during request five. All six candidate responses matched the complete Round 65 diagnostic reference for reasoning, visible text, tools, finish and token usage. The first five also matched the original Pi capture. [Round 65 trace and reference](pi-memory-round65.md)

## Allocator and workload

The candidate branches from the deployed runtime `2a4f179`. Before asking CUDA for a new plain scratch buffer of at least 64 MiB, it checks for the buffer size plus 512 MiB of physical free memory on the target device. Under pressure, it drains participating devices, releases idle scratch, and evicts eligible expert slots as needed. Each retry checks again. Pool hits still reuse existing memory. Production settings for mixed scheduling and stream-ordered expert slots were used throughout.

Review found that the original native helper could retry a failed allocation internally. The candidate uses a single-attempt native call for protected allocations so each attempt passes through the physical check. The final build passed 120 host tests and a native ABI regression that exercised the retry boundary.

## Pi memory and parity

| Observed during replay | GPU 1 | GPU 2 |
|---|---:|---:|
| Lowest free memory in the independent watchdog samples | 501.25 MiB | 513.25 MiB |
| Lowest free memory seen by allocation instrumentation | 425.25 MiB | 481.25 MiB |
| Lowest free memory immediately after a successful protected allocation | 511.25 MiB | 513.25 MiB |

The engine checked 159 large allocations and reclaimed memory on 63 checks. Reclamation totaled 15.25 GiB of idle scratch across the run. All 849 expert-slot evictions happened on request five. Two GPU 1 allocations finished at 511.25 MiB free, 0.75 MiB below the pre-allocation reserve target. All recorded physical observations stayed above the 256 MiB stop threshold.

Request five prefilled 11,511 tokens in 1.243 s. Request six prefilled all 11,586 tokens in 1.120 s and completed a 792-token tool call. Six requests ran sequentially on a fresh prefix tier, with zero prefix reuse, bounded mixed turns, allocation failures or GPU faults. The original Round 60 container then passed a fresh native and LiteLLM request.

## Cold burst at production headroom

Both images started on GPUs 1 and 2 with an empty private prefix tier. After two essays, six clients submitted distinct prompts of roughly 101k tokens each. The production control reached **69.25 MiB free on GPU 2** during prefill and the monitor stopped the clients. Immediately after the client stopped, engine metrics counted four admissions, two requests in prefill and none in decode. The server logged a kernel-scratch allocation failure about 0.6 s after the guard fired. The samples do not identify the allocation responsible for the earlier drop.

The candidate completed all 68 requests on the same workload. Six cold primes took **47.66 s**. The three long decode waves delivered **214.9, 214.1 and 218.1 tok/s** aggregate. Across the six measured coding waves the median was **516.6 tok/s** over the shared output window and **521.1 tok/s** with the upstream metric. Minimum sampled free memory was **283.25 / 427.25 MiB** on GPUs 1 / 2. Both lows occurred during the six-client cold prime, 6.41 s apart. The closest reading left only 27.25 MiB above the guard. Allocation tracing was off for the cost trial, so the call sites behind the two dips remain open. The candidate exited cleanly, and fresh requests passed on both production routes after each arm. The control supplied no matched cold priming time or throughput. Repeating the same guarded cold control would expose the same workload to an already observed capacity limit.


The two essays matched the current control in visible text and usage. All 68 candidate responses also matched the archived Round 56 control on the fields its clients captured. For long responses those include visible text, reasoning, finish and prompt length, with aggregate completion counts per measured wave. For coding they include the prompt, visible text, reasoning and usage. This historical comparison provides output evidence only.

## Matched warm decode

The control’s capacity stop left the cold speed comparison open. For a separate warm comparison, each fresh process loaded a writable copy of eight identical, checksum-verified disk files. They held the six long contexts and the coding prefix with its drafter state. The supervisor verified all 1,167,743,680 source bytes before and after each trial. Three waves requested six long outputs apiece, and seven waves requested six coding edits apiece. The first coding wave warmed the model. Rates use stream timestamps. Native counters independently check six-way decode and exact token reuse.

The first seeded control completed all 18 long requests and six edits. After the six coding streams closed, the engine briefly reported one logical request still active. The next supervisor sample showed all 24 admissions had drained. The client had already rejected the intermediate sample. The revised verifier waits for the expected admissions to drain and immediately rejects extra admissions. The partial attempt is recorded separately from the comparison.

| Median aggregate tok/s | Round 60 before | Round 66 | Round 60 after | Change vs. before / after |
|---|---:|---:|---:|---:|
| Six long generations | 214.2 | 213.3 | 213.5 | −0.42% / −0.09% |
| Six coding edits, shared window | 526.09 | 523.57 | 522.57 | −0.48% / +0.19% |
| Six coding edits, upstream metric | 534.13 | 532.14 | 526.68 | −0.37% / +1.04% |

All 60 outputs in the candidate matched each control for input, visible text, reasoning, finish and usage. All three arms reused 606,208 prompt tokens per long wave and 153,600 per coding wave. Every rate cleared the 97% floor against both controls. The measured benefit on these workloads was the ability to complete the cold burst with the guard enabled. Warm decode speed was within 1.04% of each control.

## Context and residency

On a fresh candidate boot, the 266,190-token and 520,362-token requests returned all expected receipt strings in 21.416 s and 30.005 s. Six distinct cold requests then processed 403,994 input tokens apiece and each generated 128 tokens. The monitor observed all six resident and decoding together after all 2,423,964 input tokens had been processed. The six requests completed in 202.05 s with zero prefix reuse, rotations or resumes. Across all eight requests the independent watchdog sampled minima of 743.25 / 967.25 MiB on GPUs 1 / 2. Fresh native and proxy requests both passed after restoring production.

## Live Pi coding task

Pi ran the original edit through its actual CLI, made seven tool turns, and passed both held-out Go tests. Its eighth turn produced the final answer. At visible update 32, five 24,640-token cold requests arrived. All five completed and the engine observed all six clients active together. Across both observation windows, through the last peer's first output and through its completion, the longest visible pause was **1.541 s**. Median cold TTFT was **15.559 s**. The coding task finished in **69.369 s**. Both windows had full coverage. The earlier scheduler-off live run followed a different ten-turn coding trajectory, which limits direct speed comparisons.

All 13 admissions drained, with zero new GPU Xids, process restarts or memory stops. The watchdog lows were **271.25 / 393.25 MiB**. GPU 1 came within 15.25 MiB of the 256 MiB stop. The original service passed fresh requests on both routes after this candidate boot.

## Release decision

**Round 60 remains the production default and latest checkpoint.** The first Round 66 release boot matched the historical Round 43 scores at 197/200 GSM8K and 159/164 HumanEval, with zero truncations or scoring errors. The first 100k retrieval answered correctly. During the next retrieval the independent watchdog read 915.25 MiB and then **255.25 MiB** free on GPU 2, 32.919 ms apart. GPU 1 had 953.25 MiB free and the host had 168.0 GiB available at the stop. Immediately after stopping the client the engine counted 366 admissions, one request prefilling and none decoding. All admissions subsequently drained, with zero new Xids, and the original production container passed fresh native and proxy requests.

The remaining nine release boots were skipped after this stop. The sampled 660 MiB change does not identify a particular allocation. The clean scores, capacity and performance results above remain evidence for the workloads that completed.

## Tracing the retrieval after quality scoring

On a separate candidate boot, all 364 preparatory scores and token counts matched the original run. The two serialized 100k requests were identical to the release inputs. The first retrieval returned the expected passphrase. The second completed with an empty answer, the existing Round 43 exception for this depth. The diagnostic watchdog stayed above its stop threshold. The joint minimum for each GPU across both requests was 297.25 / 359.25 MiB. During the second request alone it was 551.25 / 439.25 MiB.

Of the 153 observed successful large allocations on the second request, 151 went through the Round 66 check. Two direct GPU 2 allocations used other paths. Peer buffer growth requested 1,364.28 MiB and moved physical free memory from 2,395.25 to 1,029.25 MiB. A later 828.24 MiB kernel-scratch allocation in `DeviceCache::ensure_scratch` moved free memory from 1,269.25 to 439.25 MiB. Protecting kernel-scratch growth would address this measured shortfall against the 512 MiB pre-allocation reserve. The trace has no observation of the original 255.25 MiB crossing.

All 366 diagnostic admissions drained, and the restored Round 60 container answered the native and proxy checks. The private workstation archive is `~/.cache/ds4-flash-rs/profiles/round66-plain-preflight-20261204/`. [Measurements](../results/agents/round66-plain-scratch.json)
