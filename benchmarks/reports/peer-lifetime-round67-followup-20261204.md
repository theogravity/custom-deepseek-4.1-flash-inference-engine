# Round 67 peer-lifetime follow-up (2026-12-04)

## Finding

The pre-fix six-client R67 benchmark attempt faulted with async transients disabled and more than 10 GiB free per GPU. Its worker reported `Could not retire peer work (700)` and GPU 2 logged Xid 31 at 01:08 PST. The allocation and instruction behind that original Xid remain unidentified. The candidate image described below was built afterward; all its test windows began after 01:46 PST.

The native plain-allocation retirement path had a concrete fence gap when `DS4_FREE_ALL_DEVICES=1`: it deferred `cudaFree` behind events recorded only on the two default streams. Prompt staging, P2P transfer, expert-upload and other registered side streams were not included. `ds_create_stream` only registered streams while async transient allocation was enabled, so that registry could not help the deployed plain-allocation configuration.

## Change

- Track streams when either async transient allocation or cross-device plain-allocation retirement is enabled. Keep stream create/destroy as direct CUDA passthrough when both options are disabled.
- For cross-device physical plain frees on up to two visible devices, snapshot registered streams on every participating GPU, join those events on the owner's retirement stream, then defer `cudaFree` behind the joined completion event. If fence setup fails, explicitly synchronize each device before freeing.
- Hold the allocator lifetime mutex across MoE graph-capture setup when stream tracking is active, preventing retirement snapshots from being recorded into an in-progress capture.
- Extend regression coverage to check pending work on a registered peer side stream and both fallback drains.

## Validation

- Release build with `recipe-prefill` succeeded.
- `tests/run_moe_pressure.sh` passed against the rebuilt native archive. A separate reviewer mutation that skipped only registered peer side-stream waits failed the new assertion, confirming the host regression detects that omission.
- The two-GPU `tests/pooled_lifetime.cu` probe passed all 12 cases with `DS4_ASYNC_TRANSIENTS=0` and `DS4_FREE_ALL_DEVICES=1`. It observed a pending local or peer read both before and after `ds_free`, then verified safe same-address reuse for each path.
- Independent implementation review reported zero Major or Minor findings.
- The full `recipe-prefill,flashinfer-prefill` release build and local candidate image (`ds4-flash-rs:peer-fence-followup-20261204`, image ID `sha256:8c12574d15e8e6b17fc2aa03bdeb47c78d5834b24e0f380910de48991b171865`) started healthy with restart count zero.
- A cold 315,723-token single-client prefill completed correctly: 27.08 s to first output, 11.66k input tok/s, 29 output tokens, and the expected first code. It recorded no prefix reuse.
- The exact six-client 25,625-token edit warm-up that previously faulted completed all six streams. Each returned 1,500 tokens and included its requested function. `upstream_tok_s` was 554.6 and `whole_wave_tok_s` was 315.7 for this warm-up wave. Sampled free VRAM reached 1,194 MiB on GPU 1 and 1,076 MiB on GPU 2; the container stayed healthy with zero restarts, and there was no new Xid in that post-fix window.
- Raw receipts: [follow-up results](../results/agents/peer-lifetime-round67-followup-20261204/).

## Matched six-client comparison

All five legs used `tools/edit_scaling.py --clients 6 --waves 7`: one warm-up and six measured waves, with six simultaneous 25,625-token prompts and 1,500 completion tokens each. The vLLM server had a fresh, isolated LMCache directory per leg; host prefill experts stayed disabled. GPU power caps were 600 W each and CPU socket cap was 180 W throughout. These are same-session comparisons, not directly comparable to historical results at other power caps.

| Leg | CPU decode experts | Median `upstream_tok_s` | Median `whole_wave_tok_s` | Responses valid | Restarts / Xids |
|---|---:|---:|---:|---:|---:|
| Native A1 | n/a | 591.0 | 580.2 | 36/36 | 0 / 0 |
| vLLM on-A | on | 497.0 | 482.4 | 36/36 | 0 / 0 |
| vLLM off | off | 473.7 | 459.0 | 36/36 | 0 / 0 |
| vLLM on-B | on | 512.0 | 500.1 | 36/36 | 0 / 0 |
| Native A2 | n/a | 590.6 | 578.1 | 36/36 | 0 / 0 |

Native A1 and A2 aggregate medians were 590.8 upstream and 579.2 whole-wave tok/s. The two CPU-experts-on vLLM legs averaged 504.5 / 491.2 tok/s; native was 17.1% / 17.9% faster by those medians. CPU decode experts improved vLLM by 6.5% / 7.0% against the CPU-experts-off medians. The on-A to on-B difference was about 3%, so preserve both bracket readings.

Every response completed 1,500 tokens and included its requested function. Native per-client content and reasoning hashes were stable across waves and the A1/A2 controls. vLLM produced different content and reasoning hashes across repeated waves for each client despite identical prompts and temperature 0; this was recorded, not treated as a performance failure. These checks verify the requested edit marker and completion length, not semantic equivalence between engines. A1 dipped to about 1,012 MiB free on GPU 2 during the measured waves, close to the configured 1 GiB headroom; no Xid or restart followed. The candidate remained healthy after all legs.

Raw receipts for all five legs are in [the result directory](../results/agents/peer-lifetime-round67-followup-20261204/). The peer-fence fix passed its model-free pressure tests, 12 two-GPU lifetime cases, the cold prefill, the formerly failing six-client warm-up, and both six-wave native controls. This is strong workload validation of the concrete fence gap, but it does not prove that gap caused the earlier Xid: Rust-side cached-buffer reuse can occur without a physical free, and the original faulting allocation/operation remains unknown. Keep that limitation visible in the ledger; do not describe the Xid root cause as proven.

## Checkpoint

The reviewed candidate was `ds4-flash-rs:peer-fence-followup-20261204` (image ID `sha256:8c12574d15e8e6b17fc2aa03bdeb47c78d5834b24e0f380910de48991b171865`), built from source commit `0d34932`. After the bracket passed, the candidate remained healthy with restart count zero and was selected as the production default at that time. It was superseded by the cache-reuse lifetime follow-up, which adds fencing when the Rust pool can reissue a buffer without physical free. The unresolved original-fault attribution remains an investigation item; see [the current checkpoint report](xid-scratch-cache-20261204.md).
