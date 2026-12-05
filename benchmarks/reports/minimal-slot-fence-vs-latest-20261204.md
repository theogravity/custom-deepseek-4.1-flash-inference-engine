# Minimal expert-slot lifetime fence versus `latest` (2026-12-04)

## Question

Can the CUDA slot lifetime fix be isolated on the exact `latest` source and retain the deployed image's performance? `DS4_SLOT_ASYNC_ALLOC=1` frees expert slots asynchronously. The old path only ordered a free against the owner's main stream, while prompt staging, peer-transfer and upload streams could still read the pointer.

## Candidates

- Control: `ds4-flash-rs:latest`, image `sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`, source `dc75087`.
- Minimal fence: same source plus routing tracked slot frees through `ds_pool_free()` when `DS4_FREE_ALL_DEVICES=1`.
- Batched minimal fence: same fence plus a batched retire helper used only by `MoeCache::drop_rank_slots()`, so one reader snapshot covers each bulk rank-slot eviction.
- Batched candidate image: `ds4-flash-rs:min-slot-batch-fence-20261204`, image `sha256:34a619d8d44beaf59fd16db15d9c63bf2520f917a373c1c396d39983fa707479`.

All serving arms used production harness settings with `DS4_ASYNC_TRANSIENTS=0`, `DS4_FREE_ALL_DEVICES=1`, `DS4_SLOT_ASYNC_ALLOC=1`, and `DS4_TP2_ASYNC_PEER=0`. The candidate never enabled async transient scratch.

For continuation, the isolated candidate source patch, compose snapshots and pinned build dependency are documented in the [agent handoff](../results/agents/minimal-slot-fence-vs-latest-20261204/HANDOFF.md).

## Results

| Workload | Batched minimal fence | `latest` | Difference |
|---|---:|---:|---:|
| Six-client 400k, prime | 210.52 s | 209.86 s | +0.3% |
| Six-client 400k, wave 0 | 160.0 tok/s | 176.2 tok/s | -9.2% |
| Six-client 400k, wave 1 | 139.1 tok/s | 173.0 tok/s | -19.6% |
| Six-client coding decode, six measured waves | 496.4 tok/s | 527.5 tok/s | -5.9% |

The long-context run used seed 7202. Prompt token counts and all output content hashes matched between the candidate and the fresh `latest` repeat for prime and both decode waves. The coding decode hashes matched as well. The candidate completed six 400k requests and both decode waves with no request errors and zero new Xids; the fresh `latest` repeat also had no errors or new Xids. These are single fresh-boot arms, so the throughput deltas need confirmation, but both candidate workloads point in the same slower direction.

The earlier unbatched minimal fence also passed the 400k retrieval needle gate 5/5 with no new Xids. Its six-client 400k run completed without errors/Xids at 159.8 / 115.3 tok/s, versus the same-session `latest` run at 170.6 / 180.0. Batching improved its second wave to 139.1 tok/s, but did not close the gap. A local two-GPU delayed-reader probe passed same-device and peer-reader reuse checks in both owner directions. Independent review of the one-line fence and the batched rank-slot retirement found zero Major or Minor issues.

## Decision

**Do not promote.** The minimal fence addresses a real lifetime gap, and the 400k test passed without a fault, but the batched candidate was 5.9% slower on normal six-client coding decode and 9–20% slower on the 400k workload in this same-seed, single-boot comparison. Keep `latest` unchanged while investigating a lower-overhead lifetime scheme. The earlier fault on `latest` remains a known stability risk; this comparison does not establish that the minimal candidate is production-qualified.

## Receipts

- Raw runs: [`minimal-slot-fence-vs-latest-20261204`](../results/agents/minimal-slot-fence-vs-latest-20261204/)
- Candidate build source: `/tmp/ds4-min-slot-fence-20261204` at `dc75087` plus the minimal and batching diffs above.
- Long-context harness: `benchmarks/harness/long_ctx.sh`, six clients, 127,000 words, seed 7202, two waves.
- Short decode harness: `benchmarks/harness/decode.sh`, six clients, seven waves, varied completions.

## Follow-up: serialized allocation gate (2026-12-04)

To investigate the recoverable `pooled-scratch` OOMs seen under concurrent decode, the detached candidate added a per-device mutex around every nonzero tracked allocation's headroom check/reservation/native allocation sequence. Preflight itself remains limited to plain scratch at or above 256 MiB. The gate covers runtime scratch, MoE slots and cache preparation, attention buffers, peer-index growth, staging, dense uploads and dense projection workspace growth. Independent review found zero Major or Minor issues, including no lock-order cycle in two-device projection paths. Release build and candidate image build succeeded.

The `all-scratch-gate-v5-20261204` image completed both six-client 400k rounds and the seven-round six-stream decode-pressure workload. Every response passed its harness quality check and all requests overlapped. The 400k rounds unexpectedly reused 2.40M and 4.80M prefix tokens, so these are warm-cache observations rather than cold-prefill timings: 9.00 / 5.91 s wall time, 577.4 / 831.7 aggregate decode tok/s. The subsequent six-stream decode rounds measured 162.6, 161.4, 168.3, 118.5, 115.9, 115.4 and 116.1 aggregate tok/s.

The gate did not eliminate allocation retries: under decode pressure, device 1 fell to approximately 5–10 MiB physically free while 3.5–5 MiB scratch buffers were requested. Recovery drained pooled storage, restored about 16 GiB, and the retry succeeded. No requests failed and no new Xids appeared. This is evidence against an allocation race as the sole cause of those retries; the remaining condition is genuine transient headroom exhaustion. This run did not reproduce the freed-slot virtual-read fault, and it is not a matched performance comparison against `latest`.

**Decision: do not promote.** The all-size gate is independently reviewed but has no matched baseline, and it leaves transient allocation retries in place. The earlier batched reader-fence candidate was 5.9% slower on coding decode and 9–20% slower on 400k decode. Keep production `latest` unchanged. The async-slot lifetime fault remains unresolved as a production release issue until a candidate both passes a controlled reader-lifetime stress test and meets the matched performance gate. Raw follow-up runs: [`all-gate-v5-long-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/all-gate-v5-long-400k.jsonl) and [`all-gate-v5-decode-after-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/all-gate-v5-decode-after-400k.jsonl).

## Follow-up: preflight every plain scratch growth (2026-12-04)

The v5 trace showed a 3.5–5 MiB allocation arriving when only 5–10 MiB was physically free. The proactive preflight threshold was 256 MiB, so those allocations only recovered after an OOM. The detached v7 candidate kept the per-device allocation gate and changed preflight to check every nonzero *plain* scratch growth against the configured 512 MiB recovery margin. Async pooled transients remain excluded. The v6 startup attempt was stopped before benchmarking after diagnostic tracing was found to log every small preflight; v7 retained full preflight and restored the 256 MiB trace threshold. Independent review of both changes found zero Major or Minor findings. Release and image builds succeeded.

With tracing disabled, v7 completed two six-client 400k rounds and seven six-stream decode rounds. All nine results passed quality checks and were concurrent. The 400k rounds reused 2.40M / 4.80M prefix tokens, so they are warm-cache results: 8.96 / 5.91 s and 580.4 / 831.9 aggregate decode tok/s. Decode rounds measured 149.5, 268.3, 185.7, 258.6, 207.0, 177.3 and 242.1 aggregate tok/s (median 207.0). The service emitted no allocation OOM/retry or scratch-recovery messages; no request failed and no new Xids were observed. Compared with v5's same-shaped pressure run, retries did not recur, but this is one run per version with different generated seeds and no matched `latest` control.

**Decision remains no promotion.** Broad scratch preflight prevented the specific near-zero-headroom retry pattern in this workload, but it is not evidence that other allocation paths survive the original simultaneous 1 GiB burst, and the unsafe-read fault was not reproduced by this pressure test. Long-context throughput still needs matched comparison against `latest` and vLLM before choosing a production checkpoint. Raw runs: [`all-preflight-v7-long-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/all-preflight-v7-long-400k.jsonl) and [`all-preflight-v7-decode-after-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/all-preflight-v7-decode-after-400k.jsonl).

### Matched `latest` control

The exact `latest` image (`sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`) was run afterward with the same temporary compose settings and harness commands. It also completed every request with matching quality checks, no allocation OOM/retry messages, no request failures and no new Xids; therefore this workload did not reproduce either failure mode on either image. The 400k rounds were equally warm (2.40M / 4.80M tokens reused): `latest` took 8.51 / 5.85 s at 608.6 / 839.6 aggregate tok/s, versus v7's 8.96 / 5.91 s at 580.4 / 831.9. Seven-round decode median was 284.5 tok/s on `latest` versus 207.0 on v7 (27.2% lower on v7). This is a single sequential comparison, but all seven decode rounds favored `latest`. The broad preflight candidate is not performance-qualified and should not be promoted. Raw control runs: [`latest-control-long-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/latest-control-long-400k.jsonl) and [`latest-control-decode-after-400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/latest-control-decode-after-400k.jsonl).

### Isolated cold comparison with a 1 MiB preflight threshold

To avoid prefix-cache contamination, v8 and `latest` then ran with separate, newly created host prefix directories and the same seed (`9061204`). V8 preflighted new plain scratch buffers at or above 1 MiB, covering the observed 3.5–5 MiB allocations, and retained the reviewed per-device allocation gate. The cold six-client 400k round completed in 211.37 s on v8 and 214.81 s on `latest`; neither reused prefix tokens. The repeated warm round was 7.44 s / 709.4 tok/s on v8 and 6.70 s / 734.2 tok/s on `latest`. All prompts and outputs passed the harness checks on both images, and both maintained six-way overlap. In seven decode rounds after the cold workload, v8 measured 165.7, 283.3, 126.2, 116.6, 116.7, 116.7 and 116.5 tok/s (median 116.7); `latest` measured 240.0, 259.9, 264.9, 269.6, 268.6, 269.7 and 275.2 tok/s (median 268.6), a 56.6% lower v8 median. Neither service logged allocation OOM/recovery or request errors, and there were no new Xids. This is one sequential pair, but the performance gap is large and the cold workload did not demonstrate a safety advantage. Do not promote v8. Raw isolated runs: [`isolated-v8-cold400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/isolated-v8-cold400k.jsonl), [`isolated-v8-decode.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/isolated-v8-decode.jsonl), [`isolated-latest-cold400k.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/isolated-latest-cold400k.jsonl) and [`isolated-latest-decode.jsonl`](../results/agents/minimal-slot-fence-vs-latest-20261204/isolated-latest-decode.jsonl).
