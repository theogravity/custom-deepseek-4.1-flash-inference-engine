# ds4-flash-rs

A ground-up Rust and CUDA inference engine for [DeepSeek V4.1 Flash, Diffbot EXL3 3bpw](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), tuned for two NVIDIA RTX PRO 6000 Blackwell GPUs. The engine provides Anthropic Messages and OpenAI Chat Completions APIs and supports long contexts, concurrent sessions, prefix caching, and RAM/disk KV offload.

## Headline benchmarks

Warm 25.6k-token coding-edit decode throughput. Concurrent rates are aggregate across clients.

| Clients | Native engine | vLLM reference |
|---:|---:|---:|
| 1 | **410 tok/s** | 282 tok/s |
| 4 | **603 tok/s** | 518 tok/s |
| 6 | **573 tok/s** | 557 tok/s |

Same-session rerun at the GPU base state (600 W, no clock lock, 2026-11-29 evening, round 19 vs the vLLM recipe booted back to back; `benchmarks/reports/vllm-comparison-base-state-20261129.md`): 260 / 475 / 481 vs 253 / 497 / 547 tok/s. The table above was measured with locked clocks and with the benchmark prefixes already stored in the persistent prefix tier, whose older entries steer the model toward code-heavier edits that the drafter accepts more often (round 18d restoring them at base state: 573 / 544; computing them: 484 / 475).

Since round 19 every prompt runs on a static expert placement (hot set pinned in VRAM, cold experts pinned in host RAM and streamed through a VRAM ring; `docs/static-expert-placement.md`): after a six-client wave, 1k / 2k / 4k / 8k / 16k new tokens reach the first token in 0.33 / 0.41 / 0.73 / 1.29 / 2.32 s and 32k / 64k / 128k / 196k prompts in 4.5 / 8.4 / 16.4 / 25.0 s (round 18c: ~0.6 / 0.8 / 1.3 / 2.5 / 4.2 s and 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27 s); fresh-process 16k / 60k / 196k 2.1–2.3 / 7.5–7.8 / 24.6–24.8 s (18c: 4.4–4.7 / 7.9–9.4 / 24.7–25.3). Round 20 (same evening: GPU prompt router on the full-slot path, Engram overlap, asynchronous prefix store, half-precision peer staging, 4 prompt slices per layer, transfer-stream collect) brought fresh 60k / 196k prompts to 7.8–7.9 / 21.8–21.9 s at the GPU base state (round 19 at that state: 9.3 / 25.8; vLLM 4.7 / 14.9; `benchmarks/reports/vllm-comparison-base-state-20261129.md`). Decode under the static layout is not slower: with both arms started from an empty prefix tier it measured C4 503 / C6 545 tok/s with the drafter and 337 / 392 without, against 480 / 475 and 328 / 360 for the round-18 configuration; the C4/C6 table above was measured with the persistent prefix tier, whose stored prefixes make the model write code-heavier edits that draft better (see `docs/static-expert-placement.md`, Findings). Earlier, short prompts after decode (the usual agent turn on a cached prefix) ran their experts on the decode-format slots since round 15: 1k / 2k / 4k / 8k / 16k new tokens after a six-client wave reach the first token in ~0.55 / ~0.57 / ~1.0 / ~2.1 / ~3.55 s (round 17 with the shipped 4 GiB transient pool; the TP2 path measured 1.5–2.2 / 1.7–2.2 / 2.2–2.8 / 3.2–3.3 / 6.2 s in the same session); prompts above 24k tokens keep the TP2 rank-shard path.

The native rates are medians of six waves at 375 W per GPU. C4/C6 are the round-14 image (`ds4-flash-rs:tp2-round14-20261129`, GPU-resident decode routing; the round-13 host-path controls in the same session measured 534 / 554): wide inline MoE descriptors, an 88 GiB expert cache with a 4 GiB VRAM reserve and the stream-ordered expert-slot allocator; C1 predates them and was not remeasured. Decode returns to these rates right after long cold prompts ([shard eviction](benchmarks/reports/expert-shard-eviction-20261127.md)). Cold first output on a fresh process (round 8: head-parallel prompt attention, sampled top-512 selection): ~2.5 s at 16k, ~8.5 s at 60k and 28–31 s at 196k tokens (vLLM on this host: 2.9 / 8.1 / 20.6 s). On a server that has been decoding, part of the 322 GB checkpoint has left the 246 GB page cache and prompts read it back from NVMe; round 9 cuts prompt expert shards from the GPUs' own full slots instead of host RAM, and round 10 marks those experts' host pages cold so decode evicts them instead of the Engram tables, round 12 stops a per-layer buffer-pool reclaim that synchronized the GPU, and round 13 orders the two-GPU expert exchange with events instead of host drains: 16k ~4.4 s (was 17–19), 60k 10–11 s, 196k ~26 s; fresh-process 196k 24–25 s (vLLM 20.6 s) ([round 8](benchmarks/reports/round8-20261129.md), [experiment ledger](benchmarks/experiment-ledger.md)). vLLM reference rates were published at 600 W per GPU. Six independent ~404k-token sessions measured 304.5 aggregate tok/s in a separate run. See the reports for methods and raw data.

- [Round 67 peer-fence fix and matched vLLM bracket (2026-12-04)](benchmarks/reports/peer-lifetime-round67-followup-20261204.md)
- [Full native vs vLLM suite and async slot-lifetime follow-up (2026-12-04)](benchmarks/reports/full-native-vs-vllm-20261204.md)
- [Native engine vs the local vLLM recipe, same scripts (2026-11-29)](benchmarks/reports/vllm-comparison-20261129.md)
- [Rounds 14–17: GPU-resident decode routing, full-slot prompt tails, two races](benchmarks/reports/rounds14-17-20261129.md)
- [Round three C4/C6: host stalls and expert residency](benchmarks/reports/c46-round3-20261127.md)
- [Prefix-fix C4/C6 comparison and run data](benchmarks/reports/prefix-fix-benchmark-20261127.md)
- [Batch-aware decode optimization and matched controls](benchmarks/reports/batch-adaptive-confidence.md)
- [vLLM decode path investigation and rejected shared-budget trial](benchmarks/reports/vllm-c46-decode-path-20261127.md)
- [Long-context, cold-prefill and session-capacity results](benchmarks/reports/default-profile-headline-20261127.md)
- [All benchmark reports and raw data](benchmarks/)

## Run

Requirements: Linux, Rust, CUDA Toolkit, Docker Compose, NVIDIA Container Toolkit, and the model checkpoint downloaded to `/mnt/models/dsv41-flash-exl3`.

The previously selected TP2 Rust image is `ds4-flash-rs:tp2-peer-cache-fence-20261204` (also tagged `ds4-flash-rs:latest`, image ID `sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`), built from source commit `dc75087`; it reproduced Xid 31 on the 400k retrieval gate and is not stability-qualified. A new fenced candidate passed the two-GPU delayed-reader probe and exact 400k retrieval gate 5/5, then completed six concurrent 400k requests without new Xids or errors. Its six-client long-context decode was materially slower than vLLM, so it has not been promoted to `latest` or the production template. The benchmark harness stopped the candidate afterward; no inference container is currently running. The async transient scratch allocator remains disabled (`DS4_ASYNC_TRANSIENTS=0`); only expert-slot allocation remains stream ordered. [Full native vs vLLM benchmark and lifetime follow-up](benchmarks/reports/full-native-vs-vllm-20261204.md) · [Xid lifetime history](benchmarks/reports/xid-scratch-cache-20261204.md) · [Round 67 measurements](benchmarks/reports/kernel-scratch-round67.md)

The benchmark workstation uses the pinned image alias. For a local build, prepare the exact runtime and export its own image override from this repository.

```sh
runtime=dc75087
build_dir=$(mktemp -d)
git worktree add --detach "$build_dir/runtime" "$runtime"
git clone https://github.com/flashinfer-ai/flashinfer.git "$build_dir/flashinfer"
git -C "$build_dir/flashinfer" checkout 946200de1ae94fc93fdd0926f0a13afd1fa7f0f1
(cd "$build_dir/runtime" && DS4_FLASHINFER_DIR="$build_dir/flashinfer" CARGO_TARGET_DIR="$build_dir/runtime/target" cargo build --release --locked --features recipe-prefill,flashinfer-prefill)
export DS4_TP2_IMAGE=ds4-flash-rs:peer-fence-local-build
docker build --label "org.opencontainers.image.revision=$runtime" -t "$DS4_TP2_IMAGE" "$build_dir/runtime"
```

Start the profile from this repository with the pinned alias or the local build override.

```sh
export LITELLM_MASTER_KEY='your-local-litellm-key'
export DS4_RUN_UID="$(id -u)" DS4_RUN_GID="$(id -g)"
install -d -m 700 "$HOME/.cache/ds4-flash-rs/prefix"
docker compose -f compose.yml -f deploy/profiles/tp2-prefill.yml up --no-build -d --wait
curl -fsS http://127.0.0.1:8001/health
```

The root Compose file enables the recommended measured TP2 coding defaults: the 8k prefill chunk, LFU expert eviction, peer-index split, batch-aware speculative confidence, batched top-k, output consensus, repeated-output lookup, and text caching. It serves six resident sessions with a 512k context and RAM/disk KV rotation. The `tp2-prefill.yml` overlay selects the pinned benchmark image. For this workstation’s existing `model-cli` setup, select the configured image with `model-cli switch dsv41-flash-rust`; the vLLM profile remains available as `dsv41-flash-exl3`.

## Project guide

| Topic | Documentation |
|---|---|
| API clients, context limits, KV offload | [Serving guide](docs/serving.md) |
| Reproduce benchmarks | [Benchmark index](benchmarks/) |
| Architecture and tuning options | [Engine guide](docs/engine.md) |
| Build and test | [Testing guide](docs/testing.md) |
| Historical experiments and profiles | [Experiment ledger](benchmarks/experiment-ledger.md) · [Development history](docs/development-history.md) · [Compose profiles](deploy/profiles/) |

## Benchmark workstation

| Component | Configuration |
|---|---|
| CPU | AMD Ryzen Threadripper PRO 9965WX, 24 cores / 48 threads |
| Memory | 256 GB DDR5-5600 |
| Inference GPUs | 2 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB each |
| Desktop GPU | NVIDIA GeForce RTX 5080, excluded from benchmarks |
| Storage | Samsung 9100 PRO NVMe drives |

The reported native coding results use 375 W per inference GPU. Detailed CPU/GPU settings and their benchmark dates are in [workstation measurements](benchmarks/results/workstation/).

## License

The engine, tools, and documentation are licensed under MIT. Model weights, CUDA libraries, and third-party dependencies retain their respective licenses. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
