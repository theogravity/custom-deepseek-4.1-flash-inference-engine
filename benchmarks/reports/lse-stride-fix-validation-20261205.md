# FlashInfer LSE stride fix: GPU validation and promotion (2026-12-05)

Validates the root-cause fix for the prompt-path `Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_READ` ([fix doc](../../docs/flash-mla-lse-stride-fix-2026-12-05.md), [core analysis](release-trace-core-20261205.md#catch-on-2026-12-05-0644-pst-sparse_mla_prefill_mg_kernel-read-window-indices-that-held-lse-floats), TODO item 2). Branch `fix/flash-mla-lse-stride`, commit `191959e`, on the production line `prod/drop-slot-fence` (`ccd79c8`). The fix passes the launch head count as FlashInfer's `stride_out_lse` (it was 64 for the 32-head head-parallel launch) and adds a launch guard.

**Outcome: every check passed, and the fix is promoted.** Production now runs `ds4-flash-rs:tp2-r68-lse-fix-20261205` (= `ds4-flash-rs:latest`, `sha256:0c7edefe…`, revision `191959e`) with `DS4_LAZY_CAPACITY=1`.

| Check | Result |
|---|---|
| Model-free canary, old code (`ccd79c8`) | **fails**: window index row 0 col 0 = `1088838262` (`0x40e6…`, the FP32 LSE 7.20), expected 1; no Xid |
| Model-free canary, fixed code | passes; 64-head parity test passes on both |
| Cold six-client 404k coding primes, fixed image | **17 of 17 clean**: no Xid (17 → 17), no core, no CUDA error; all 102 responses hash-identical to the reference |
| Coding decode, fixed vs `latest` (F/L/F) | 299.0 / **299.8** / 298.4 tok/s median; decode hashes identical (42/42 per arm, warm-up wave included) |
| 25k C6 (3 waves), fixed vs `latest` | 528.1 vs 520.4 tok/s; identical 12/12 |
| Cold ~196k prompt, fixed vs `latest` | TTFT 16.22 vs 16.13 s; identical reasoning and content hashes |
| Needles, fixed | 400k **5/5**. 100k 4/5 at the 400-token budget (depth 0.3 empty) and **5/5** with 2,000 tokens. This is the known reasoning-budget miss of rounds 39, 40 and 43 |

## Setup

- **Builds.** The fix worktree `/tmp/ds4-fix-lse` was built with `cargo build --release --locked --features recipe-prefill,flashinfer-prefill`, with FlashInfer `946200de`. The image `ds4-flash-rs:tp2-r68-lse-fix-20261205` copies that binary (sha256 `67a68a11…`, byte-identical to the binary extracted from the image). It is labelled `org.opencontainers.image.revision=191959e…`.
- **Runs.** Harness `production.env` (Round 68a: `DS4_LAZY_CAPACITY=1`, `DS4_HEAD_PARALLEL_PREFILL=1`), `NO_RESTORE=1`, 600 W on GPUs 1 and 2. Every boot was fresh with an empty prefix tier. GPU core dumps were on (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, generation flags `skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory`, no `skip_abort`; `core-compose.yml`). The container env was recorded per arm (`<label>.env`).
- **Runner.** `arm.sh <label> <kind>` covers the kinds `prime`, `coding`, `gate`, `needle` and `needle100k2k`. `session.sh` stops on any new Xid, core, fatal CUDA log line or client failure. Free VRAM is sampled every 2 s and native `/metrics` every 30 s.
- **Xid baseline.** 17 before the canaries, 17 before the prime loop, 17 at the end.

## 1. Canary on old and new code

`cuda_flash_head_parallel_lse_leaves_window_indices_intact` is model-free. It fills the workspace with `0xff`, runs the 32-head window launch for `(pos, batch)` = (300, 256), (0, 5) and (371, 200), and checks that every window index still holds what `flash_indices` wrote and that every LSE value of the tile is finite. It ran on host GPU 1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 DS4_TEST_DEVICE=0`) with production stopped.

- **Fixed (`191959e`)**: `cuda_flash_head_parallel_lse_leaves_window_indices_intact ... ok` and `cuda_flash_mla_matches_cpu_mean_and_scalar_attention ... ok`. The CPU test `flash_lse_writes_stay_below_window_indices` also passes. Log: `test-fix-gpu.log`, `test-fix-cpu.log`.
- **Old (`ccd79c8`)**, in worktree `/tmp/ds4-fix-lse-old`: the fix's test file plus test-only probes (`old-canary-scaffold.diff`). The probes are `ds4_flash_lse_floats` at the slice's own stride and the `ds4_attn_flash_lse_layout` layout probe without the guard. The launch keeps its stride of 64. Result: **`FAILED`** at `pos=300 batch=256 window index row=0 col=0, left: 1088838262, right: 1`. `1088838262` is `0x40E6_xxxx` = 7.1985 as FP32, an LSE value in the index slice, the same pattern as the production core (`0x40e6567e` = 7.20 was among its loaded "indices"). The 64-head parity test passes on the old code as well. No Xid. Log: `test-old-gpu.log`.

The canary covers the window-only launch (`width = 0`). The dual launch used by compressed layers has the same stride argument and is covered by the hash gates below, which all compare cleanly.

## 2. Reproducer loop

`six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1` was run cold, one prime per fresh boot. Session order (09:12–10:49 PST): FC1 (fixed, coding), LC1 (`latest`, coding), FC2 (fixed, coding), then P1–P15 (fixed, prime only).

| Arms | Image | Primes | Prime s | Faults | Hashes |
|---|---|---:|---|---|---|
| FC1, FC2, P1–P15 | fixed | **17** | 212.3–213.7 | none (Xid 17 → 17, 0 cores, 0 fatal lines) | all `1aaacc0f 8f09b580 5d7f1662 88a83d2a 5ce94bd7 a104425f` |
| LC1 | `latest` | 1 | 212.6 | none | same |

- The prime time is unchanged (the pre-fix loops measured 211–215 s).
- Minimum free VRAM during the primes was 96–956 MiB on GPU 1 and 396–878 MiB on GPU 2.
- One `MoE allocation OOM resource=kernel-scratch … recovery=retry` line (P11) recovered at once, as such lines did in the lazy-capacity gates. Per-arm values are in `primes-summary.txt` and `<label>.meta`.

**Hash identity.** Every fixed-image response equals the `latest` reference. The doc's one legitimate source of a mismatch (an unfixed run that silently read a negative LSE as a masked index) therefore did not show up in the reference. The reference was stable across all 39 completed pre-fix primes (below; 39/39 match all six hashes), which fits that: a silent drop needs the same scheduling inversion as a fault, but a negative LSE.

**Fault rate, reconciled.** The fix doc says "2 in 14 coding primes plus the arena-ab-C1 core (3 in 15)", and the core report says "2 in 12". Both counts stop early. Every cold 404k coding prime with this seed recorded on 2026-12-05 on images that carry the bug:

| Session | Primes | Faults |
|---|---:|---:|
| release-trace-coding (`latest` A1 + coding-1 to 3) | 4 | 2 |
| release-trace-core | 8 | 0 |
| vllm-gap-coding (A1, A2) | 2 | 0 |
| profile-coding-404k | 2 | 0 |
| alloc-flags-coding (C1–C7, S0, S1, X1–X6b) | 18 | 0 |
| arena-ab (C1 first attempt + 7 more) | 8 | 1 |
| **Total** | **42** | **3** (about 1 in 14) |

At 1 in 14, 17 clean primes would occur by chance about 28% of the time (12 clean: about 41%). At the 3-in-15 rate the plan assumed, the figure would be 2%. **The prime loop alone is therefore weak statistical evidence.** The proof of the fix is deterministic:

- the core shows LSE floats in the index row;
- the source arithmetic predicts exactly that overlap;
- the canary reproduces the overwrite on every run of the old code and never on the fixed code.

The 17 primes show that the fixed image brings no new fault, hash change or slowdown on the reproducer.

## 3. Gates

The gate session ran 10:49–11:04 PST, with fresh boots for GL (`latest`), GF (fixed), NF (fixed) and NF2 (fixed).

| Gate | `latest` | Fixed | Identity |
|---|---|---|---|
| 25k C6 (`decode.sh` `CLIENTS=6 WAVES=3 VARY=7`, external) | 484 / 557, mean 520.4 tok/s | 492 / 564, mean 528.1 tok/s | identical 12/12 (`compare_outputs.py`) |
| Cold ~196k prompt (`prompts.sh`, `SEED=424242`, 195,787 tokens) | TTFT 16.13 s (12,136 tok/s) | 16.22 s (12,073 tok/s) | reasoning `f9abc6d4…`, content `fdcab191…` in both |
| 400k needles (`needles.py --seed 4102 --words 127000`) | (5/5 in the Round 68a gates) | **5/5** | — |
| 100k needles (`--seed 3901 --words 32000`) | — | 4/5 (depth 0.3 empty at 400 tokens); **5/5** with `--max-tokens 2000` | — |
| Coding decode (`long_decode.py`, vllm-gap histories, 6 clients, 768 tokens, 6 rounds) | LC1 299.8 tok/s median | FC1 299.0, FC2 298.4 | all 42 decode responses per arm identical (7 waves incl. warm-up) |

All gate boots finished with Xid 17 → 17, no core, no fatal line and no OOM line. The lowest free VRAM was 30 MiB on GPU 1, in one 2 s sample about 24 s into the NF2 100k prefill. Every other sample in that boot was at least 874 MiB, and the server logged no OOM and no retry. The fix changes no allocation (the LSE slice keeps its size), and the Round 68a flag experiment recorded 18–94 MiB troughs in the same regime. This is noted, not attributed to the fix.

The 100k depth-0.3 miss is the known answer-budget case: rounds 39, 40 and 43 and the 2026-12-04 run recorded the same empty answer at 400 tokens and a correct answer with 2,000.

## Promotion (11:04 PST)

1. `docker tag ds4-flash-rs:tp2-r68-lse-fix-20261205 ds4-flash-rs:latest` (`sha256:0c7edefe…`).
2. `deploy/profiles/tp2-prefill.yml`: the default image is now `ds4-flash-rs:tp2-r68-lse-fix-20261205`.
3. `~/llm/model-cli/templates/models/dsv41-flash-rust.yml`: image line changed, then `model-cli sync` was run twice. The generated `~/llm/models/dsv41-flash-rust.yml` carries the new image.
4. `model-cli switch dsv41-flash-rust`. The container is `serving` and healthy on `ds4-flash-rs:tp2-r68-lse-fix-20261205`, with `DS4_LAZY_CAPACITY=1` and `DS4_HEAD_PARALLEL_PREFILL=1` in its env. A smoke request returned `'lse fix ok'` (`finish_reason=stop`). Xid count 17.
5. Main line:
   - `prod/drop-slot-fence` and then `fix/flash-mla-lse-stride` were merged into `main` with real merge commits. Both merges were clean.
   - `grep -rn 'ds_slot_free_batch\|free_slots' native src tests` is empty.
   - `native/`, `src/`, `tests/`, `Cargo.*`, `build.rs`, `Dockerfile` and `compose.yml` are identical to `191959e`.
   - The merged tree builds (`build-main.log`).
   - `main` no longer carries the stream-wide slot fence, so a build from `main` is the production code again.

The previous production image `ds4-flash-rs:tp2-peer-cache-fence-20261204` (`dc75087`) stays on disk for rollback. To roll back, revert the image line in the template and run `model-cli sync` twice and then `model-cli switch dsv41-flash-rust`.

## Receipts

[`results/agents/lse-fix-validation-20261205/`](../results/agents/lse-fix-validation-20261205/):

- Builds and tests: `build.sh`, `build-*.log`, `docker-build.log`, `test-fix-cpu.log`, `test-fix-gpu.log`, `test-old-gpu.log`, `old-canary-scaffold.diff`.
- Runners: `arm.sh`, `session.sh`, `core-compose.yml`, `runner.log`, `session-A.specs`.
- Summaries: `primes-summary.txt` (`hashes.py`), `coding-summary.txt` (`summarize_coding.py`, copied from the vllm-gap run).
- Per arm: `.meta` (image id and revision, Xid before and after, OOM, fatal and core counts), `.env`, `.vram`, `.metrics.jsonl`, `.metrics-final.json`, `.server.log`, `.xid`, `.prefixls`.
- Workload outputs: `*-coding404k.jsonl`; `FC1/LC1/FC2-decode.jsonl`; `GL/GF-25k-c6.jsonl`; `GL/GF-196k.jsonl`; `NF-needles-{400k,100k}.jsonl`; `NF2-needles-100k-2k.jsonl`.

The frozen per-arm prime histories and the prefix tier were deleted; the prime hashes above cover them.
