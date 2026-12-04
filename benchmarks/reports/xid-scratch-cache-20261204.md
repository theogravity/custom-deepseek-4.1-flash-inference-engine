# Scratch-cache lifetime fix (2026-12-04)

## Finding

After the Round 67 physical-free fence fix, a second lifetime gap remained in the deployed plain-allocation configuration. With `DS4_ASYNC_TRANSIENTS=0`, `Dev::Drop` returned the allocation to the Rust scratch pool without retiring a generation. `Pool::checkout()` therefore could immediately hand the same pointer to another request even when a registered side stream on the peer GPU was still reading it. Physical-free fencing does not help when the buffer is reused without calling `ds_free`.

## Change and regression

`Dev::Drop` now records the pool epoch whenever either async scratch allocation or native cross-device tracking is enabled. The Rust flag parser matches native `DS4_FREE_ALL_DEVICES` semantics (any value beginning with `1` enables tracking).

The ignored two-GPU CUDA regression uses ordinary scratch allocation. It initializes an owner buffer, queues a host callback that holds a registered peer stream, queues an actual peer DMA copy behind that callback, then drops the source `Dev` and probes the pool while the read is pending. Once the callback is released, the test checks the peer copy, confirms the allocation becomes reusable, and verifies same-address reuse. A mutation that restores the old async-only `Dev::Drop` behavior fails with “pool reissued scratch while peer side-stream read was pending.” The regression passed with `DS4_ASYNC_TRANSIENTS=0` and `DS4_FREE_ALL_DEVICES='1 '`.

The source and test received an independent review with zero Major or Minor findings. The pure flag-parity test and CUDA regression both passed. The release binary built with `recipe-prefill,flashinfer-prefill`; `git diff --check` passed.

## Workload validation

The candidate image `ds4-flash-rs:tp2-peer-cache-fence-20261204` (also selected as `ds4-flash-rs:latest`) is `sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`, built from source commit `dc75087`. The production compose profile ran with async transients disabled, peer frees enabled, 1 GiB expert headroom and six sequence slots.

- Seven six-client waves of 25,625-token edits all completed 1,500 output tokens and contained each requested function (42/42 responses). Six measured waves had median throughput of 588.3 upstream and 575.4 whole-wave tok/s, about 0.43% and 0.65% below the prior native medians of 590.8 and 579.2. GPU power limits were 600 W, but this follow-up was not run as a paired power-control bracket, so treat the throughput comparison as indicative rather than a controlled result.
- A fresh 100,000-word prompt (315,717 tokens) had zero prefix reuse and completed correctly in 28.94 s to first output, at 10.91k input tok/s.
- Repeating the earlier seed (315,723 tokens) reused 315,712 prefix tokens, produced first output in 0.88 s and completed in 1.17 s; the cold-only checker rejected it as a cold sample, as expected. This cache-hit receipt is retained separately.
- The service remained healthy with restart count zero. A kernel journal search for `Xid` after the candidate start returned no matches. Manual VRAM spot checks during the six-client waves and fresh cold prefill suggested free memory approached 1 GiB and dipped below it, respectively; those readings were not timestamped or persisted, so their minima cannot be independently regraded.

Raw outputs are in [the result directory](../results/agents/xid-scratch-cache-20261204/). This validates the tested lifetime paths and workloads, but it does not prove which allocation or instruction caused the original Round 67 Xid. Keep that attribution unresolved and continue tracing other cross-stream reader paths.
