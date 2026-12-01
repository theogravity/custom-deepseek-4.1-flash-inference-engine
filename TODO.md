# TODO — hand-off (2026-11-30, end of day)

Read this first, then `benchmarks/experiment-ledger.md` (every experiment, with
verdicts — do not repeat a rejected row) and `docs/research-next-levers-2026-11-30.md`.

## State

- Production: `dsv41-flash-rust`, image `ds4-flash-rs:tp2-round28-20261130` (12k prompt chunks, 12 GiB transient pool, BF16 residual streams), launched by
  `model-cli switch dsv41-flash-rust` from the generated `~/llm/models/dsv41-flash-rust.yml`
  (source of truth: `~/llm/model-cli/templates/models/dsv41-flash-rust.yml`; after editing it run
  `cd ~/llm/model-cli && go run . sync`). Engine deploy profile: `deploy/profiles/tp2-prefill.yml`.
- Branch `perf/prefill-round3` (pushed). Build:
  `DS4_FLASHINFER_DIR=/tmp/flashinfer cargo build --release --locked --features recipe-prefill,flashinfer-prefill`
  then `docker build -t ds4-flash-rs:<tag> .`. `cargo check` without those features fails with
  spurious errors — always pass them. Unit tests: `cargo test --release --locked --features ...`
  with `CUDA_VISIBLE_DEVICES=<GPU 0 uuid> DS4_TEST_DEVICE=0` (GPU 0 is the spare RTX 5080, sm_120 too).
- Measured today (stock clocks, idle host, equal state, `benchmarks/scripts/run.sh`):

  | config | C4 tok/s | C6 tok/s | fresh 60k / 196k prompt |
  |---|---|---|---|
  | round 20d (start) | 477* | 502* | 7.78 / 21.68 s |
  | round 22 | 570 | 542 | 7.44 / 20.59 s |
  | round 23 | 581–585 | 551–554 | (unchanged) |
  | round 24 (+ grouped rotations / window writes, pool classes off) | 588 | 554–560 | 7.50 / 20.63 s |
  | round 27 (prompt rounds 25–27) | 490* | 506–523* | 6.40 / 17.1 s, 505k 50.4 s |
  | round 28 (live: + BF16 residual streams) | 497* | 521* | 6.18 / 16.5 s, 505k 48.7 s |

  *varied-prompt decode benchmark (`edit_scaling.py --vary 11`); the fixed-prompt benchmark
  reported 588 / 559 for the same class — use `--vary` for any output-class comparison.
  | vLLM recipe, base state | 497 | 547 | 4.7 / 14.9 s |

  *depressed by host contention during the run (see "traps").

## Standing rules (from the owner)

- Cards stay stock (no clock locks, no power changes): numbers must be comparable to vLLM.
- Every validated win becomes the default immediately: compose + profile + template + sync +
  `model-cli switch`. Keep changes that gain anywhere and are flat elsewhere; reject only on
  a clear regression. Ledger row for every A/B.
- Gates: decode changes = alternating C4/C6 arms on the same image (`run.sh`, 7 waves) with
  per-request output hashes compared (`benchmarks/scripts/hashcmp.py`); prompt-path changes =
  fresh-boot 60k/196k (`pt.sh`) plus the 6.2k greedy identity check and 5 fresh 196k stability runs (`repro196.sh <label> 5 ...`); class changes =
  `~/llm/patches/dsv41-bench/quality_probe_sandboxed.py` (GSM8K-200 98.5 %, HumanEval-164 97.6 %).
- Polls ≤ 60 s, long runs with `nohup`, never a self-matching `pkill -f`, run scripts with
  `env -u SHELLOPTS bash script.sh`, root steps only via the owner. Production shares the GPUs
  with every test container (port 8001): stop it first, restore it after (`model-cli switch`).

## Open items, in recommended order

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
2. **Prompt path** is 1.4× behind vLLM on fresh long prompts (20.6 vs 14.9 s at 196k). Fresh
   profile (`profemb.sqlite` analysis in the ledger): both GPUs idle 4 %, one GPU alone 51 %
   (owner-only residual path ≈ 9 %, P2P copies the other side waits on ≈ 18 %: the 168 MB fp32
   reduced expert output per layer and the TP-dense wires). Candidates not yet tried: a bf16
   residual stream (`h` is bf16-exact everywhere; halves expand/prepare/move20 traffic, exact),
   overlapping the 168 MB collect with the owner's remaining expert work by giving the owner a
   slightly larger expert share (needs a non-parity placement rule; `DS4_OWNER_DIV` 3/4 went the
   wrong way), fusing `finish` (K-slot sum) into `expand_prepare`.
3. **Expert kernel `project`** (decode, ~0.95 ms per layer per GPU, the largest kernel): check its
   achieved bandwidth against 1.79 TB/s with a standalone cold-weight harness like
   `benchmarks/scripts/gemvbench/bench2.cu` (that one covers the dense GEMV, which is already at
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

- A change measured only on decode can regress prompts: pool size classes were flat on C4/C6
  but cost fresh 196k +6 %. Run `pt.sh` too for anything that touches allocation or copies.

- Decode numbers taken while a `cargo build`, image build or the quality probe's sandboxes run
  on the host are 15–20 % low. Only compare back-to-back arms on an idle host.
- Host phase timers that wrap a sync point (router read-back, `cudaMemcpyPeer`, pageable memcpy)
  report GPU queue drain, not cost — size candidates from nsys (`prof-c6nvtx.sh`,
  `benchmarks/scripts/homes_prof.py` for states / host ranges / a kernel timeline).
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

- Harness copies in `benchmarks/scripts/` (`run.sh` C4/C6, `pt.sh` fresh 60k/196k with
  `DS4_PREFILL_TIMING=1`, `prof-c6nvtx.sh`, `override.yml` passthroughs, `hashcmp.py`,
  `homes_prof.py`, `agg.py`, `gemvbench/`); live copies and all results of the last days in
  `/tmp/c46` (`sel.log` is the run log). Profiles: `/tmp/c46/*.sqlite` (`profc6r22` = production
  decode, `profemb` = round-21 prompt, `profhomes` = two-home decode).
- Flags: `docs/engine.md`. Design docs: `docs/session-parallel-attention.md` (two homes, decode
  per-layer budget), `docs/static-expert-placement.md`, `docs/tree-speculation-design.md`.
