# Round 65. GPU memory during consecutive Pi tool calls

The archived Pi session showed scratch allocation failures on GPU 1 during request five. On replay, both GPUs briefly went below 256 MiB free during that request. On a fresh boot of the production Round 60 image, the first four responses matched the archive. A faster memory watchdog stopped the replay 43 ms into the fifth request, before any cold peers or mixed scheduling. The client disconnected, the engine drained, and the original service passed fresh native and LiteLLM checks.

## Archived session

The original 2.09-second sampling interval began during request four, spanned all of request five, and ended 114 ms after request six was sent. The watchdog took no sample during request five. Host GPU 1 went from 1,038 to 222 MiB free across that interval. Six pooled-scratch failures during request five caused the engine to evict 397 expert slots across retries. Request five completed. The original log identifies neither the start of that sampled drop nor the allocation responsible for the 222 MiB reading. [Original Pi study](visible-pi-round60.md)

The frozen requests contained 1,648, 1,851, 2,607, 2,798, 11,511 and 11,586 input tokens. Request four generated 8,693 tokens. Request six extends the fifth input by 75 tokens. The archived engine reported zero prefix tokens restored over the six admissions.

## Production configuration replay

We replayed the archived HTTP bodies in order and preserved the gap between completion of one response and dispatch of the next. The isolated Round 60 service used its deployed allocator, mixed scheduler and 1 GiB of expert headroom. Its prefix directory started empty. A runtime-library observer recorded large CUDA allocations and NVML free memory, while a separate sampler checked both cards and enforced the 256 MiB GPU and 4 GiB host-memory floors.

During a 34.6 ms sampling interval in request five, host GPU 2 went from 1,053.25 to 153.25 MiB free. Three successful plain allocations on the attention prefill path account for 895 MiB of the 900 MiB drop. All three buffers were still allocated when the watchdog stopped the client. Each row shows physical free memory observed around the call.

| GPU 2 prefill call | Allocation | Free before | Free after |
|---|---:|---:|---:|
| `linear_dev_split` | 358 MiB | 1,053.25 MiB | 695.25 MiB |
| `forward_head_parallel` | 358 MiB | 695.25 MiB | 337.25 MiB |
| `linear_dev_upper_groups_on_peer` | 179 MiB | 333.25 MiB | 153.25 MiB |

GPU 1 also crossed the floor between watchdog samples. The allocation observer recorded 395.25 → 37.25 MiB around a successful 358 MiB attention projection, followed by failed allocations. By the watchdog sample, GPU 1 had recovered to 265.25 MiB.

The faster watchdog caught an earlier event on a different card than the archived guard. The final allocation succeeded while taking GPU 2 below the floor. A retry triggered only by an allocation failure would miss that call. The engine had one active request and recorded zero bounded mixed turns. The candidate container exited cleanly with zero restarts or new GPU Xids.

## Sixth request with extra expert-cache headroom

A second traced boot raised expert-cache headroom from 1 GiB to 16 GiB per GPU so the diagnostic could reach request six. All six requests completed. Each of the first five matched the original response, including its reasoning, tool call, usage and finish. The original sixth stream ended after its role frame, leaving no completed response for comparison.

The engine prefilled all 11,586 input tokens in 1.154 s and emitted a 792-token tool-call response. Both the fifth and sixth native prefill logs reported zero prefix reuse. The sixth turn recorded twenty 1,357.5 MiB allocations for the weighted MoE output on GPU 1. GPU 2 repeatedly allocated two 362 MiB attention buffers and a 181 MiB output-projection buffer. From send to completion the observed successful allocations of at least 64 MiB totaled 52.71 GiB on GPU 1 and 18.34 GiB on GPU 2. These sums count successive allocations over time. The largest simultaneous set of newly allocated, traced plain buffers held 6,289.75 MiB on GPU 1 and 905 MiB on GPU 2. The watchdog sampled minima of 11,709.25 and 15,203.25 MiB free on GPUs 1 and 2 during the turn.

The replay directly identifies a capacity problem during cold prefill of one growing tool transcript. The original GPU 1 event still has multiple possible causes across its sampling interval. The 16 GiB setting was used to measure demand. A production candidate can now test the previously measured physical headroom check before large plain scratch allocations on these same six bodies, at the normal expert-cache budget, followed by the decode and task-equivalence checks. [Earlier physical headroom experiment](scratch-preflight-round51.md)

The [measurement packet](../results/agents/round65-pi-memory.json) includes allocation sites, token counts and restore checks. The private archive is `round65-pi-memory-20261204`, with manifest SHA-256 `ad3b3fc6e27d0cca495b94c97e3616a4c336050f5218c642cd646da41d8f5d28`.
