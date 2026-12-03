# Round 61. Scratch lifetime across two logical devices

The released engine's pool helper ordered all declared reads before retirement or cached reuse in six CPU cases. Four deliberately omitted dependencies in copies of the recorded traces were each detected. These results cover the helper given the streams and submissions in the test. The allocation responsible for the historical GPU fault remains unidentified.

| Scenario | Allocation owner | Operations per trace | Result for each owner |
|---|---|---:|---|
| Normal retirement | 0 and 1 | 38 | One free covered both main streams, owner staging and expert work, and peer transfer work |
| Partial submission and stream teardown | 0 and 1 | 33 | A peer stream with an admitted read completed before unregistering. Work skipped after cancellation contributed no read |
| Two snapshots followed by reuse | 0 and 1 | 85 | Each snapshot covered its generation. Two cached reuses and two final frees included all required reads |

The host harness compiles the original `native/pool_lifetime.cuh` (Git blob `2a47a4eb7f429719d728570c0d520596982c5f1d`) against a symbolic CUDA shim. The harness supplies read markers. The header emits the allocation, synchronization, record, wait and free calls. The checker tracks which reads each stream and each event generation covers. A free can be enqueued once the retire stream is ordered after every reader. Host reuse requires completed reads. The normal-case sensitivity check drops a recorded peer wait and the two-generation check drops the wait for a new expert read after reuse. Each edit fails on both owner orientations. [CUDA event management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

Run `python3 tests/scratch_lifetime/check.py` from the engine checkout with Python 3 and a C++17 compiler. The program builds into a temporary directory and prints the six machine-readable results. [Harness](../../tests/scratch_lifetime/trace.cpp) · [Checker](../../tests/scratch_lifetime/check.py) · [Recorded results](../results/agents/round61-scratch-lifetime.json)

The native sources have ten stream-creation call sites using `ds_create_stream`. Nine request nonblocking streams. The shard builder uses the wrapper's default flags. The six cases exercise nonblocking side streams and modeled partial submission. Device execution, the blocking shard-builder path, concurrent submissions and Rust's query-based cache reuse still need direct observation. The next comparison is a trace of normal engine work matching each scratch allocation's actual readers and reuse to its recorded dependencies. Round 43 continues to serve with plain scratch.
