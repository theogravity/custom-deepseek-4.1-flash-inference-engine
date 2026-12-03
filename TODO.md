# TODO — hand-off (2026-12-02)

## State (round 43)

- Production runs `ds4-flash-rs:tp2-round43-20261202`, built from `95667ea`, on host GPUs 1 and 2. Scratch uses ordinary CUDA allocation (`DS4_ASYNC_TRANSIENTS=0`), expert slots use the async pool, allocate-first is enabled, and expert headroom is 1 GiB per GPU. Async peer transfer remains disabled.
- Checkpoints are `checkpoint-2026-12-02-round43` in the engine and `checkpoint-2026-12-02-dsv41-round43` in the setup repo. The matched quality and timed test results are in the [experiment ledger](benchmarks/experiment-ledger.md), [ten-boot gates](benchmarks/results/decode/round43-release.json) and [hybrid trials](benchmarks/results/decode/round43-hybrid.json).
- The release gate passed the two-essay burst into six 101k requests, five fresh 196k boots, a 505k prompt and six 401k clients. Fresh coding throughput at one, four and six clients was 323.1, 548.7 and 554.9 tok/s. The explicit always-async configuration also passed its release gate. Its costs depend on prior traffic.

## Opportunities after round 45 (2026-12-02)

Round 43 is the latest checkpoint. Round 44 tested expert placement and round 45 tested a higher idle-prefill cap. Both retained the release settings. [Round 44](benchmarks/reports/expert-placement-round44.md) · [Round 45](benchmarks/reports/idle-prefill-round45.md)

1. **Share a cold prefix among requests that arrive together.** Admission looks for a completed snapshot. Several requests can all miss before the first one publishes it. Count simultaneous cold misses with identical token prefixes at existing checkpoint boundaries on representative agent traffic. Count only rows beyond what each request already restores. If substantial, try computing one prefix and letting the other requests restore its completed target and drafter state. Compare cold first-output latency and total wave time on shared-module edits, independent long contexts and warm hits. Check output hashes and what happens if the first request cancels. [Offline sizing and workload limits](benchmarks/experiment-ledger.md#cold-prefix-overlap-screen-2026-12-02) · [Admission](src/model.rs)
2. **Give streaming clients a decode turn between long foreground prefills.** Today each prefilling session can run a physical chunk before the batch of ready decoders runs. Inject one, three and five independent cold prompts during an already-streaming edit. Across repeated bursts, record the output-event gap spanning arrival, the longest gap while the requests overlap and the stream-wide p95. If gaps grow with the number admitted, try one full prefill chunk per scheduler turn while decode is ready, rotating among prompts. Keeping physical chunk sizes fixed preserves the existing compute boundaries for the test. Compare cold-prompt time to first output, whole-wave time and greedy outputs as well. The existing mixed client records aggregate decode and cold first-output latency. This test also needs timestamps on the ongoing streams. [Scheduler step](src/model.rs) · [Existing mixed client](tools/mixed_prefill_decode.py)

3. **Improve draft accuracy at a fixed verification budget for sustained decode.** On six 400k essay contexts the historical code drafter averaged 0.77 accepted proposals per learned round. Lowering the confidence gate bought extra accepted tokens but made the run slower. A specialist drafter would need to predict the target more accurately at the same cost. In a learned round that emits one target token, moving from 0.77 to 1.00 accepted at equal round time would yield about 13% more tokens in that phase. First compare the released and code-tuned heads on held-out prose, tool calls and edits at matched verification rows. Measure accepted tokens, round duration, end-to-end tok/s and output parity on round 43 before investing in training. [Confidence-gate results](benchmarks/experiment-ledger.md) · [Verification and commit](src/model.rs)

The November hand-off below is historical. The tensor-core decode indexer shipped in round 33. The first-position tree probe put the estimated single-client gain at 4–5% more tokens per round before verification cost. The median per-layer imbalance in expert work across GPUs was 8%. Balancing it could recover about 2% of total layer time before peer transfers. Fixed async scratch remains worth a sustained warm 401k crossover test. [Decode experiments](benchmarks/experiment-ledger.md) · [Allocator evidence](benchmarks/reports/revisit-round43.md#async-scratch)

## Round 43 follow-up

1. Diagnose the first cold 25k edit after a restored 401k wave in hybrid revisions `692a6e1` and `47d73c9`. Both reported a GPU virtual read fault, on different cards. In the second trial both GPUs had drained and the scratch backing change had completed. The faulting allocation remains unknown. Both trials stay on `experiment/round43-hybrid-scratch`. The later `91e6593` slot-reuse experiment has host tests only.
2. The separate `DS4_TP2_ASYNC_PEER=1` path remains an independent investigation.
3. Cold 196k TTFT was 15.25–15.26 s on five fresh release boots. The last recorded vLLM recipe reference was 14.9 s.

The maintained scripts in [benchmarks/harness](benchmarks/harness/README.md) load production settings before applying per-run overrides.

---

# Earlier hand-off (2026-11-30, end of day)

Read this first, then `benchmarks/experiment-ledger.md` (every experiment, with
verdicts — do not repeat a rejected row) and `docs/research-next-levers-2026-11-30.md`.

## State

- Production: `dsv41-flash-rust`, image `ds4-flash-rs:tp2-round32-20261201` (quantized-input reuse, BF16 MoE output, rank-shard drop, 12k prompt chunks, 12 GiB transient pool, BF16 residual streams and query/output halves, stage stream, boot warm-up, persistent peer pages, 4-slice collect, 4-slice `wo_b`), launched by
  `model-cli switch dsv41-flash-rust` from the generated `~/llm/models/dsv41-flash-rust.yml`
  (source of truth: `~/llm/model-cli/templates/models/dsv41-flash-rust.yml`; after editing it run
  `cd ~/llm/model-cli && go run . sync`). Engine deploy profile: `deploy/profiles/tp2-prefill.yml`.
- Branch `perf/prefill-round3` (pushed). Build:
  `DS4_FLASHINFER_DIR=/tmp/flashinfer cargo build --release --locked --features recipe-prefill,flashinfer-prefill`
  then `docker build -t ds4-flash-rs:<tag> .`. `cargo check` without those features fails with
  spurious errors — always pass them. Unit tests: `cargo test --release --locked --features ...`
  with `CUDA_VISIBLE_DEVICES=<GPU 0 uuid> DS4_TEST_DEVICE=0` (GPU 0 is the spare RTX 5080, sm_120 too).
- Measured today (stock clocks, idle host, equal state, `benchmarks/harness/decode.sh`):

  | config | C4 tok/s | C6 tok/s | fresh 60k / 196k prompt |
  |---|---|---|---|
  | round 20d (start) | 477* | 502* | 7.78 / 21.68 s |
  | round 22 | 570 | 542 | 7.44 / 20.59 s |
  | round 23 | 581–585 | 551–554 | (unchanged) |
  | round 24 (+ grouped rotations / window writes, pool classes off) | 588 | 554–560 | 7.50 / 20.63 s |
  | round 27 (prompt rounds 25–27) | 490* | 506–523* | 6.40 / 17.1 s, 505k 50.4 s |
  | round 28 (+ BF16 residual streams) | 497* | 521* | 6.18 / 16.5 s, 505k 48.7 s |
  | round 29 (+ BF16 query/output halves) | — | — | 6.14 / 16.3 s, 505k 48.1 s (first request after boot) |
  | round 30 (live, `tp2-round30b`: stage stream, warm-up, peer pages, sliced collect, sliced `wo_b`) | 428† | — | 4.67 / 15.42 s warm, first request after boot 15.4–15.8 s, 505k 44.1 s |

  | round 31 (live: + rank-shard drop) | 519 / 503‡ | 523 / 505‡ | 196k 15.3–15.5 s first request after boot; six × 404k cold 203 s (vLLM 265–287) |

  †Measured on the non-production decode config (see Traps). ‡Production config, `--vary 11`:
  clean boot / after a fresh 60k prompt.

  Measurement note: the fresh-prompt numbers up to round 29 are the first request after a boot
  (`pt.sh`), which carried ~1.2 s of one-time first-use cost; vLLM's 4.7 / 14.9 s were measured on
  a warm server. Round 30 boots with a warm-up prompt (`DS4_WARMUP`), and `/tmp/c46/ptx.sh`-style
  runs (one 16k prompt first) are the like-for-like comparison.

  *varied-prompt decode benchmark (`edit_scaling.py --vary 11`); the fixed-prompt benchmark
  reported 588 / 559 for the same class — use `--vary` for any output-class comparison.
  | vLLM recipe, base state | 497 | 547 | 4.7 / 14.9 s |

  *depressed by host contention during the run (see "traps").

## Standing rules (from the owner)

- Cards stay stock (no clock locks, no power changes): numbers must be comparable to vLLM.
- Every validated win becomes the default immediately: compose + profile + template + sync +
  `model-cli switch`. Keep changes that gain anywhere and are flat elsewhere; reject only on
  a clear regression. Ledger row for every A/B.
- Gates: decode changes = alternating C4/C6 arms on the same image (`benchmarks/harness/decode.sh`, `WAVES=7`) with
  per-request output hashes compared (`harness/analysis/compare_outputs.py`); prompt-path changes =
  fresh-boot 60k/196k (`harness/prompts.sh`) plus the 6.2k greedy identity check and 5 fresh 196k stability runs (`repro196.sh <label> 5 ...`); class changes =
  `~/llm/patches/dsv41-bench/quality_probe_sandboxed.py` (GSM8K-200 98.5 %, HumanEval-164 97.6 %).
- Polls ≤ 60 s, long runs with `nohup`, never a self-matching `pkill -f`, run scripts with
  `env -u SHELLOPTS bash script.sh`, root steps only via the owner. Production shares the GPUs
  with every test container (port 8001): stop it first, restore it after (`model-cli switch`).

## Open items, in recommended order

-2. **Where we stand vs vLLM (2026-12-01, stock GPUs, same harness):** prompts at parity or ahead up
   to 196k (60k 4.58 vs 4.7 s; 196k 15.2 vs 14.9 s best-ever vLLM; vLLM measured 29.8 s on this boot),
   505k 43.5 vs 38.6 s best-ever; six × 404k cold 203 vs 254 s; agent-turn tails 0.52–1.79 vs
   0.58–2.67 s; C1 decode 293 vs 260. Behind: C6 decode at 25k (484 vs 531, `--vary 7`) and C6 decode
   at ~400k contexts (169 vs 204 tok/s, `tools/long_ctx_decode.py`). Ruled out for decode this session
   (ledger): NOWAIT, two homes, both owner-divisor directions, dot tiles, pool eviction / trim, lower
   draft gates. Remaining decode levers are structural: per-expert tensor parallelism for decode
   (rank shards on both GPUs, ~5–8 % est.), attention on both GPUs (needs KV on both: memory),
   CUDA-graph capture of the per-layer attention segment, or tree speculation (helps C1–C3 only).
   Untested: `DS4_DECODE_INDEX_MMA=1` (tensor-core decode indexer; new output class, run the probe).

-1. **Decode after prompts (production config):** −3 % after a fresh 60k prompt (C4 519 → 503,
   C6 523 → 505). Production runs at ~6 GiB free VRAM after prompts (expert cache at the headroom);
   a 15 s nsys of the non-production config showed the mechanism (synchronous `cudaFree` /
   `cudaMalloc` / `cudaMemGetInfo` in `res_acquire` / `res_launch` / `attn_q`); check whether the
   same stalls explain the 3 % here before tuning `DS4_MOE_HEADROOM_MIB`. C6 vs vLLM (547, fixed
   prompts) is the remaining decode gap — re-measure vLLM with `--vary 11` first.

0. **More BF16 storage (user preference, 2026-11-30):** the residual streams are BF16 since round 28.
   Remaining fp32 containers of BF16-valued tensors on the prompt path: the query tensor out of the
   `wq_b` GEMM (537 MB per GPU per layer, still written fp32 by `scatter_result`), the attention
   output `o` before `wo_a`, the branch inputs `x`, and the TP-dense wires. Probe and `--vary` decode
   any class change; one-item probe flips are acceptable to the owner.

1. **Group the remaining per-session / per-call decode launches** (same recipe as round 23,
   `docs/engine.md` → `DS4_GROUP_ATTN`, code in `src/attention.rs` `forward_group` /
   `apply_span` / `finish_span`, kernels at the end of `native/attention_fast.cuh`). Census of a
   round-22 C6 layer per GPU (`benchmarks/experiment-ledger.md`, "Host-side budget" and the
   kernel census in `docs/research-next-levers-2026-11-30.md`): `transform_heads` ×6 (q rotation,
   window pack, output rotate per span), `mx_sum` ×8 and dense `prepare` ×6 (per projection),
   `rotate_input`/`rotate_output`, `normalize_rows`, `interleave`, `expand_prepare`, `mix_update`,
   `finish`, `shared_swiglu`, `select_tile`, `build_decode_descriptors`. Each grouping is worth
   roughly 1 % at C6; keep per-token arithmetic identical and gate with hash identity. Start with
   the per-span `ds4_attn_transform` calls (q rotation before, output rotation in `finish_span`)
   and `ds4_attn_window` — they are per span like the attention core was.
2. **Prompt path** (round 30: 4.81 / 15.93 s warm vs vLLM 4.7 / 14.9; 505k ≈ 46 vs 38.6 s).
   Round-29 profile at 12k chunks (ledger, "Round-29 prompt profile"): a full layer is ~43 ms
   profiled, both busy 22, owner alone 14.5, peer alone 7; ~9.5 ms per layer are exposed PCIe copies
   at ~54 GB/s. Done in round 30: the x stage no longer blocks the owner, peer pages only send new
   rows, the 126 MB peer-sum collect is pipelined in 4 slices. Remaining, in order:
   a. Done: `DS4_WOB_SLICES=4` (−3 %). `DS4_DEFER_FINISH` (finish interleaved with the residual) was flat.
   b. Extend the collect slicing into the owner's residual chain (`expand_prepare`,
      `hc_proj_parts` per slice as the sums land) — needs the MoE epilogue and the fused residual
      in `src/batch.rs` to run per slice.
   c. Slice the MoE x copy to the peer the same way (the peer idles ~5 ms per layer waiting
      for x, the 63 MB wo_b result and the routes).
   d. The head-parallel pages + picks copy (now ~7 MB window pages + 25 MB int32 picks + new rows)
      still blocks both GPUs ~0.6 ms: picks could cross as int32 deltas or be computed per side.
   e. `expand_prepare` reaches ~50 % of DRAM bandwidth (2.0 ms per full layer at 12k rows):
      the branch output `y` and the produced input are still fp32.
3. **Expert kernel `project`** (decode, ~0.95 ms per layer per GPU, the largest kernel): check its
   achieved bandwidth against 1.79 TB/s with a standalone cold-weight harness like
   `benchmarks/harness/kernels/gemv_bench.cu` (that one covers the dense GEMV, which is already at
   0.9–1.3 TB/s and should be left alone).
4. **Tree speculation** (`docs/tree-speculation-design.md`): kernels `ds4_attn_sparse_fast_tree`
   and `ds4_markov_tree` exist and are tested; the integration (per-path CSA2 compressor state,
   Engram per node, acceptance walk) is unstarted. Multi-day; helps single-agent latency.
5. **Two homes** (`docs/session-parallel-attention.md`, `DS4_HOMES=2 DS4_HOMES_MERGE=1`,
   `native/homes.cu`): complete and exact (60/60 outputs identical) but −11 % at C6 because one
   host thread issues ~95 small kernels per layer per GPU and the lanes never overlap. Shelved.
   Only revisit after item 1 has cut the per-layer launch count by several ×, or with a host
   thread per home (needs `Runtime` split into shared weights + per-thread device cursors).

## Rejected today — do not redo (details in the ledger)

- FP16 peer-sum collect on prompts (`DS4_HALF_COLLECT`): no gain. Fused GEMV (`DS4_FUSED_GEMV`): last-CTA ordered split sum and cooperative grid-sync forms are
  4–25 % slower. Transient pool size classes / eviction (`DS4_POOL_CLASSES`), pinned H2D ring
  (`DS4_PINNED_H2D`): flat (left on, harmless). `DS4_HEAD_PARALLEL_PREFILL=0`: 17–23 % slower.
  `DS4_TP_DENSE=0`: invalid above chunk 512. Single home (`DS4_HOME=0`): flat on prompts and
  decode; its sibling prompt class passes the quality probe. Owner divisor 3/4, chunk 12k/16k,
  cold ring 512, spec K 5/10, two-lane decode pipeline, two-chunk prefill pipelining, no-wait
  decode, device-built prompt descriptors, context-parallel attention, CPU cold experts,
  FP8 staging: all earlier rows.

## Traps

- **Decode harness config (found 2026-12-01):** `/tmp/c46/run.sh` (and `run2`/`run3`) passed only the round
  flags; the test override then defaulted `DS4_HOT_PIN=0`, `DS4_COLD_PROMPT=0`, no cold plan,
  `DS4_FULL_TAIL_ROWS=24576`, `DS4_RECIPE_PREFILL=0`, a 4 GiB pool — not production. Decode numbers
  from gate scripts before 2026-12-01 are for that config (prompt numbers were fine: `pt.sh` /
  `repro196.sh` export the base set). The override's base defaults now match production
  (backup `override.yml.bak-20261201`).

- A change measured only on decode can regress prompts: pool size classes were flat on C4/C6
  but cost fresh 196k +6 %. Run `harness/prompts.sh` too for anything that touches allocation or copies.

- Decode numbers taken while a `cargo build`, image build or the quality probe's sandboxes run
  on the host are 15–20 % low. Only compare back-to-back arms on an idle host.
- Host phase timers that wrap a sync point (router read-back, `cudaMemcpyPeer`, pageable memcpy)
  report GPU queue drain, not cost — size candidates from nsys (`benchmarks/harness/profile.sh` and its
  `analysis/nsys_*.py` scripts).
- The transient pool, pinned uploads and cudaMemGetInfo churn are not on the C4/C6 critical path.
- New kernels that fault (Xid 31): write a per-kernel unit test on GPU 0 and run the test binary
  under `/usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck`. Today's fault was a buffer
  handle (`GpuBuffer`) passed where its device data (`ds4_attn_data(handle)`) was needed.
- `pkill -f "<pattern>"` matches the shell running it unless the pattern cannot match itself
  (write `pkill -f "run.sh homes[2]"`).
- Prompt classes: fresh boot (TP2 shards), warm (full-slot `project`), static layout (S8B) and
  swapped-parity homes produce different but legitimate outputs; decode arithmetic is placement
  independent (rank-slot collect). Compare against the right class (`/tmp/c46/qual-halfQ-1.json`
  is the round-20b..23 prompt class reference for the 6.2k greedy prompt).

## Where things are

- Benchmarks: `benchmarks/harness/` (README there: drivers, release gate, profiling, analysis; maps
  the old `/tmp/c46` script names used in the ledger to the harness scripts).
- Flags: `docs/engine.md`. Design docs: `docs/session-parallel-attention.md` (two homes, decode
  per-layer budget), `docs/static-expert-placement.md`, `docs/tree-speculation-design.md`.
