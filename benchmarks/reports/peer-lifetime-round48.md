# Round 48 CUDA buffer lifetime and cold-prefix replay

The round 47 immediate-arrival control failed on host GPU 2 during its third cold three-request wave. The kernel journal recorded an Xid 31 virtual read from a graphics compute client. The worker first reported CUDA 700 while joining peer work. The log contained neither the faulting kernel name nor the allocation that backed the address. The failing boot and the first round 48 comparison used plain scratch, stream-ordered expert slots and 1,024 MiB expert headroom. [Round 47 fault receipt](../results/agents/round47-prefix-wait.json)

## Repairs

- The owner GPU copies attention page data and selected row indices into peer allocations. The index buffer and newly created page stores can come from the peer scratch pool. The old event covered the preceding attention launch. A later user of the same allocation could still have work queued on the peer when the owner started copying. Each mirror now records the current peer stream position and waits for it on the copying stream. A host test advances the peer clock between two mirror submissions. The original implementation failed the ordering check and the repaired implementation passed. [Attention mirror](../../native/attention.cu) · [Regression tests](../../tests/moe_pressure.cu)
- Plain buffer retirement previously accepted an owner-only event when setup of the peer fence failed. The allocator now requires the configured fences or a successful drain of all participating devices before freeing the allocation. A failed drain stops the worker. The next checked scratch allocation surfaces errors encountered while collecting prior frees. [Plain allocator](../../native/dense.cu)
- If a descriptor copy or cold expert kernel submission fails, the engine drains its stream before releasing the pinned descriptor slab, activation or output. The synchronous metadata option copies on the consuming stream and waits before it returns the host vectors. Wide-group staging is now an argument of the individual acquisition, so a failed prefill cannot change how the next decode or preload obtains an expert. [Cold recipe](../../native/recipe_prefill.cu) · [Expert acquisition](../../src/moe.rs)

Host tests exercised the partial-copy, failed-event, failed-drain and subsequent-reuse cases with GPUs hidden. The Rust release suite passed 111 tests. On the two inference cards, the attention pair error-cleanup test and FlashInfer numerical comparison with the CPU and scalar attention references also passed. The historical fault had no earlier reported submission error that would identify one of the error paths as its cause.

## Serving comparison

The workload uses three captured Pi first turns and three fresh private prefix tiers. Each boot schedules the ten-wave completion protocol on revision `7c2d170`. The settings match round 43 except for diagnostic capture and the stated headroom change in each comparison. In the middle boot, two clients wait through the leader's complete SSE reply on known cold or partially cached inputs. Timing starts when all three clients are ready. All arms enable lightweight CUDA core capture in case of another fault, which can affect absolute timings. The benchmark retains the 256 MiB free-VRAM guard and checks both kernel events and worker restarts. [Client and comparator](../pi-edit/README.md#timing-the-wait-for-a-shared-cold-prefix) · [NVIDIA GPU core dump settings](https://docs.nvidia.com/cuda/cuda-gdb/#gpu-core-dump-support)

At 1 GiB headroom, all three boots completed all three cold shared waves. Median completion times were 16.10, 8.22 and 16.07 s in immediate, coordinated and immediate order. All 28 completed responses on the coordinated boot and all 25 on the final control matched the first control. All 72 snapshots present on all three boots had identical verified payloads. On the final control's last partial-restore wave, the guard stopped the benchmark clients when GPU 2 had 110 MiB free. The server was still running, with zero restarts and zero new Xids. This leaves the ten-wave bracket at 1 GiB incomplete. The guard did not fire on either of the first two boots.

At 2 GiB headroom the first immediate control completed eight waves, including all three cold shared waves. Its 24 responses matched the historical control. On the single-request priming wave, GPU 1 had 100 MiB free and GPU 2 had 1,688 MiB. The guard stopped the clients with the worker still running. There were zero Xids. Expert-cache headroom influences cache size, while transient demands can consume the remaining space during a request. Both stopped trials and their resource readings are retained. [Guard-stop receipts](../results/agents/round48-prefix-guard-stops.json)

All ten waves finished on each 4 GiB boot. Every response matched across the three arms, including each proposed tool action and its arguments. The 80 persisted target and draft payloads matched byte-for-byte across the three verified tiers. GPU free memory stayed above 3,400 MiB at the two-second samples. The worker recorded zero restarts and the kernel journal recorded zero Xids. [Serving receipts and snapshot checks](../results/agents/round48-prefix-replay.json)

| Whole-wave elapsed time, seconds | Immediate before | Wait for completion | Immediate after |
|---|---:|---:|---:|
| Three cold shared prefixes, median | 16.31 | 8.33 | 16.13 |
| Cold within-wave median first output, median across waves | 14.94 | 7.15 | 14.78 |
| Partial restore | 9.70 | 5.93 | 9.75 |
| Fully warm repeats, median | 1.37 | 1.45 | 1.36 |
| Distinct original session markers | 16.81 | 16.51 | 16.44 |
| Ordinary edits | 2.37 | 2.37 | 2.36 |

The two waiting clients reused 49,152 additional input rows each in all three cold waves. Both fixed-size headroom changes applied only to benchmark servers. The original fault did not recur across seven benchmark boots, including both guard stops. The historical instruction and allocation remain unidentified. This trial establishes the latency available to known matching clients and qualifies the repaired binary for the native scheduling experiment.
