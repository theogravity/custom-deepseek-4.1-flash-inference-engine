# Native Rust vs vLLM benchmark (2026-12-04)

## Summary

The original Rust image was faster on unique cold prompts and on the short coding-decode fixture; vLLM was faster on the six-client 400k long-context decode waves. Exact-repeat prefix-cache hits were faster on Rust. A subsequent stream-fenced candidate passed the targeted Xid and 400k completion gates, but its long-context throughput remains materially below vLLM, so it has not been promoted. The vLLM runs completed without new Xids or request errors.

## Method

Both servers used the same two RTX PRO 6000 Blackwell inference GPUs, the same endpoint, API key, tokenizer, prompt seeds and harness definitions. The vLLM image was `dsv41-flash-1017-exl3-3bpw-sm120-lmcache`; the Rust image was `ds4-flash-rs:peer-cache-fence-20261204` (`sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`). vLLM was started after stopping the Rust benchmark container. The paired workloads were run sequentially, not in an alternating power-control bracket, so small differences should be treated as directional.

Cold prefill used unique prompts at approximately 60k, 196k and 505k tokens on an already loaded server. TTFT and effective prompt throughput are `prompt_tokens / TTFT`. Warm prefix tests sent the exact same prompt a second time. Their effective rates are prompt-equivalent cache-hit rates, **not** compute-only prefill rates. The server's `/reset_prefix_cache` endpoint returned 404; the third request remained a cache hit.

Short decode used six waves per concurrency after the script's initial wave, with seven unique completions per wave. The first single-client wave is the first observation for that fixture after server warm-up and other prefill requests; it is not a fresh-process/no-prefix cold decode. The first four- and six-client waves followed the single-client prompts and are not cold observations. `shared_tok_s` reports decode throughput after first output; `whole_wave_tok_s` also includes TTFT. Long-context decode used six clients and two waves after priming six shared-prefix prompts; the two-wave sample is noisy and cache-assisted.

## Results

| Metric | Prompt size / clients | Native Rust | vLLM | Rust vs vLLM |
|---|---:|---:|---:|---:|
| Cold TTFT | 60k | 4.75 s | 8.61 s | 1.81x faster |
| Cold prefill effective rate | 60k | 12,638 tok/s | 6,976 tok/s | +81% |
| Cold TTFT | 196k | 15.93 s | 19.86 s | 1.25x faster |
| Cold prefill effective rate | 196k | 12,285 tok/s | 9,856 tok/s | +25% |
| Cold TTFT | 505k | 47.28 s | 50.61 s | 1.07x faster |
| Cold prefill effective rate | 505k | 10,681 tok/s | 9,977 tok/s | +7% |
| Exact-repeat TTFT | 60k | 0.07 s | 0.84 s | 12.0x faster |
| Exact-repeat prompt-equivalent cache-hit rate | 60k | ~857k tok/s | ~71k tok/s | 12.0x |
| Exact-repeat TTFT | 196k | 0.07 s | 0.28 s | 4.0x faster |
| Exact-repeat prompt-equivalent cache-hit rate | 196k | ~2.80M tok/s | ~699k tok/s | 4.0x |
| Exact-repeat TTFT | 505k | 0.17 s | 0.47 s | 2.8x faster |
| Exact-repeat prompt-equivalent cache-hit rate | 505k | ~2.97M tok/s | ~1.07M tok/s | 2.8x |
| First-wave decode | 1 client | 271 tok/s | 183 tok/s | +48% |
| Warm decode median | 1 client | 294 tok/s | 241 tok/s | +22% |
| Warm decode median | 4 clients | 518 tok/s | 449 tok/s | +15% |
| Warm decode median | 6 clients | 529 tok/s | 487 tok/s | +9% |
| Six-client 100k prime | 6 × ~101k | 48.8 s | 55.8 s | Rust 13% faster* |
| Six-client 100k decode, median of 2 waves | 6 clients | 184.7 tok/s | 179.3 tok/s | Rust 3% faster* |
| Six-client 400k prime | 6 × ~401k | 172.1 s | 189.6 s | Rust 10% faster* |
| Six-client 400k decode waves | 6 clients | 174.6 / 166.0 tok/s | 193.1 / 188.3 tok/s | vLLM 11–13% faster* |

`*` Long-context measurements are two-wave, shared-prefix, cache-assisted observations, not isolated decode-only benchmarks. Interpret the small 100k difference with high uncertainty.

## Stability and quality

The Rust candidate passed GSM8K (197/200) and HumanEval (159/164). The 100k needle check found 4/5 targets; one answer was empty at the normal 400-token output limit, and its 2k-token retry was interrupted. During the 400k needle check, the server logged `Could not retire plain CUDA memory (drain device after stream-fence failure, error 700); terminating worker`. The kernel recorded Xid 31, `FAULT_PDE ACCESS_TYPE_VIRT_READ`, on GPU 2 (`PCI:0000:f1:00`). The container restarted once. This makes the quality/capacity gate incomplete and leaves the Rust candidate unqualified despite its speed results.

vLLM completed the six-client 100k and 400k long-context runs with zero request errors and zero new Xids. During the 400k run, all six prompt calls returned successfully; priming took 189.64 s and the two decode waves reached 193.1 and 188.3 aggregate tok/s.

The Xid was observed after the Round 67 physical-free and scratch-cache retirement fixes, with `DS4_TP2_ASYNC_PEER=0`. Its precise allocation/use remains unconfirmed; the engine log showed expert-slot evictions before the failure, but temporal proximity alone does not establish cause. Preserve this as an open lifetime fault and do not infer that async scratch is the offending allocation from this run.

## Stream-fenced slot retirement follow-up

The source audit found a concrete unsafe retirement path: with `DS4_SLOT_ASYNC_ALLOC=1`, `ds_slot_free()` queued `cudaFreeAsync` on the owning device's `ds_stream()`, even when `DS4_FREE_ALL_DEVICES=1` was tracking readers on staging, peer-transfer and expert-upload streams. The fix routes slot retirement through the same cross-device registered-reader join used for pooled transients. Retirement errors now terminate the worker rather than silently leaking a slot and continuing. Rust eviction loops batch frees so one reader snapshot covers a group of evictions; partial eviction errors still retire pointers already removed from the cache.

The two-GPU CUDA lifetime probe passed delayed local and peer reads, observed safe address reuse on every tested path, and checked both owner-device directions. On the `ds4-flash-rs:slot-fence-20261204` build, the exact cold 400k needle workload passed 5/5 targets with zero restarts or new Xids. The follow-up batched image completed six concurrent 400k requests and two decode waves with zero request errors, restarts or new Xids. It logged recoverable pooled-scratch OOM retries while more than 14 GiB physical memory was free; these did not fail a request.

The batched build's verified same-session measurements were: cold unique prompt TTFT/rate 4.70 s / 12,804 tok/s at 60k, 15.65 s / 12,506 tok/s at 196k, and 47.03 s / 10,745 tok/s at 505k. Exact-repeat cache-hit TTFT was 0.042 / 0.071 / 0.168 s (effective prompt-equivalent rates 1.44M / 2.77M / 3.01M tok/s; these are cache-hit rates, not compute prefill). Short coding decode averaged 295.7 / 504.0 / 493.5 aggregate tok/s at 1 / 4 / 6 clients, versus the vLLM reference's 240.9 / 448.6 / 487.1. The six-client 400k prime took 210.1 s and its two decode waves reached 153.6 / 117.6 tok/s, materially below the vLLM reference's 189.6 s and 193.1 / 188.3 tok/s. Earlier native long-context runs were also noisy; the short-decode uplift does not erase this long-context gap.

A final six-client 400k profile on the rebuilt candidate averaged 990 ms per 12,288-row prompt chunk. Host timing attributed about 722 ms to MoE and 226 ms to attention, versus 1.7 ms average capacity-query time; `cap_evict_sum` was zero for almost every chunk and `upload_evict_sum` averaged 0.01 ms. This makes repeated slot-retirement fencing an unlikely main cause of the prefill gap. The same run logged recoverable pooled-scratch allocation retries while 14–16 GiB was physically free. It primed in 210.1 s and the single measured decode wave was 154.8 tok/s, with no request errors, restarts or Xids. The failure behind those pool retries and the long-context decode deficit remain the next performance investigation. Raw timing is in `slot-batched-profile-400k.server.log` and `slot-batched-profile-400k.jsonl`.

| Metric | Workload | Fenced Rust candidate | vLLM reference | Comparison |
|---|---:|---:|---:|---:|
| Cold TTFT / prefill rate | 60k | 4.70 s / 12,804 tok/s | 8.61 s / 6,976 tok/s | Rust faster |
| Cold TTFT / prefill rate | 196k | 15.65 s / 12,506 tok/s | 19.86 s / 9,856 tok/s | Rust faster |
| Cold TTFT / prefill rate | 505k | 47.03 s / 10,745 tok/s | 50.61 s / 9,977 tok/s | Rust faster |
| Exact-repeat cache-hit TTFT | 60k / 196k / 505k | 0.042 / 0.071 / 0.168 s | 0.84 / 0.28 / 0.47 s | Rust faster; cache hits |
| First C1 wave, decode rate / first-token delay | 1 client | 262.1 tok/s / 2.31 s | 189.8 tok/s / 0.28 s | Rust higher decode rate; first output slower |
| Warm short decode | 1 client | 295.7 tok/s | 240.9 tok/s | Rust +23% |
| Warm short decode | 4 clients | 504.0 tok/s | 448.6 tok/s | Rust +12% |
| Warm short decode | 6 clients | 493.5 tok/s | 487.1 tok/s | Rust +1% |
| Six-client 400k prime | 6 × ~401k | 210.1 s | 189.6 s | Rust 11% slower |
| Six-client 400k decode | two waves | 153.6 / 117.6 tok/s | 193.1 / 188.3 tok/s | Rust slower; noisy two-wave sample |

Treat the peer-read-after-free cause as a strong source-level diagnosis, not proof that every historical Xid had that exact allocation. The targeted fault workload now passes, but the 400k long-context performance gap remains open. The initial warm-probe attempt was marked failed by the cold-only validator despite full prefix reuse; `cold_prefill.py --expect-cache-hit` was added, independently reviewed, and all three verified cold/warm pairs passed with matching response hashes. Use the `*-verified.jsonl` receipts as the authoritative same-image prompt figures. The `latest` tag and production model template have not been changed. Candidate raw data is under `results/agents/full-native-v-vllm-20261204/slot-batched/`.

## Raw data

The adjacent `results/agents/full-native-v-vllm-20261204/` directory contains the native and vLLM JSONL measurements, prompt receipts, decode VRAM samples, logs, hardware inventory and methodology. Key files are `native/native-cold.jsonl`, `native/native-decode-c*.jsonl`, `native/native-long-*.jsonl`, `native/native-quality-*`, `vllm/vllm-cold.jsonl`, `vllm/warm-prefix.txt`, `vllm/vllm-decode-c*.jsonl` and `vllm/vllm-long-*.jsonl`.
