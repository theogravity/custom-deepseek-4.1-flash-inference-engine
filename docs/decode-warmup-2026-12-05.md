# Decode warm-up at boot (TODO item 1, step 2), 2026-12-05

Branch `experiment/decode-warmup`. Desk work only: the GPUs were reserved for other benchmarks, so
nothing here has run on a GPU and no performance result is claimed. Line numbers refer to this
branch.

## 1. What the 2.31 s first-token figure is

The "First C1 wave" row in `benchmarks/reports/full-native-vs-vllm-20261204.md` (2.31 s native
versus 0.28 s vLLM) comes from `results/agents/full-native-v-vllm-20261204/slot-batched/decode-c1.jsonl`,
wave 0, `first_s = 2.306`. The matching server log
(`slot-batched/slot-batched-suite.server.log`, line 15) shows that request as a **cold prompt**:

```
prefill tokens=25625 reused=0 seconds=2.282
```

Every later wave shows `reused=25600 seconds=0.05–0.11`. That request was not even the first after
boot: two 60k requests (one cold, one a prefix hit) preceded it, and both decoded with the drafter
(`speculative source=learned rounds=9`). So the drafter's weights and the 1-to-8-row verification
shapes were already warm when it arrived. The earlier native run on the same fixture
(`native/native-decode-c1.jsonl`) had wave 0 `first_s = 0.111`, because its prefix tier already held
the fixture. vLLM's wave 0 was 0.278 s for 25,625 tokens. vLLM's measured cold rate is 7–10k tok/s,
so a cold prompt of that size would take 2.5 s or more. The vLLM request was therefore very likely a
prefix-cache hit. The 2.31 s versus 0.28 s gap is mainly a prefix-state difference between the arms
(cold 25.6k prefill at ~11.2k tok/s against a cache hit), not a first-shape decode cost. The wave-0
decode rate (262 tok/s) is inside the range of the later waves (260–329 tok/s), and the first C4/C6
waves show no TTFT outlier either. A decode warm-up cannot remove a cold prefill. At most it can
remove the first-use costs listed below, some of which sit on the first request's TTFT path. The GPU
validation in section 5 is designed to separate the two.

## 2. First-use costs a real request paid after the prompt-only warm-up

The prompt-only warm-up (`DS4_WARMUP=1`, prompt-only mode) runs one 24,776-token prompt with
`limit = 2`. That limit disables the drafter: `start_request` creates a `DraftState` only when
`limit > 2` (`src/model.rs:882`), and `needs_draft` uses the same rule (`src/model.rs:838`). It does
run one 1-row target decode step at 24.8k, because the second token comes from a plain step with
`remaining = 0`. So 1-row decode shapes, the decode descriptor-count mirror
(`native/moe.cu:2054–2060`, pinned host buffer plus event), the peer links and the kernel scratch
are already warm. It never runs any of the following.

### 2a. On the first request's TTFT path: the drafter's prompt observation

1. **Feature capture on the final prompt rows.** `capture_features` is true only when a draft
   exists (`src/model.rs:1350`). That adds a `rows × 3 × DIM` buffer and the `residual::capture`
   kernel at layers 37–39 (`src/batch.rs:781–783`).
2. **DSpark observe** (`src/model.rs:1401` → `src/draft_attention.rs:201`). It allocates three
   ring buffers per session (`draft_attention.rs:239`, per request), runs the `mtp.0.main_proj`
   projection, norm, rotary angles, the `key_values` projections of all three MTP stages, and the
   `ds_draft_store` kernel.
3. **Lazy dense-weight upload.** Every dense matrix and vector is copied to the device on its
   first use: `Runtime::linear_dev` (`src/runtime.rs:1643`), `raw_bf16` (`:1432`) and `vector_ptr`
   (`:1595`) insert into `rt.matrices`/`rt.vectors` on a miss, reading from the mmapped checkpoint
   (cold pages come from NVMe). The `mtp.*` weights read in observe (`main_proj`, `main_norm`,
   `attn.wkv`, `kv_norm`) were therefore uploaded inside the first real request's prefill.

### 2b. First decode step with the drafter (single client)

4. **First proposal, `draft::propose_many`** (`src/draft.rs:105`). Its first call uploads the rest
   of the MTP weights lazily, through the same `runtime.rs` paths: `wq_a`, `q_norm`, `wq_b`,
   `wo_a`, `wo_b`, `attn_sink`, the three stages' hyper-connection vectors, `mtp.2.norm`, the
   Markov head's two 129,280 × 256 BF16 tables (`runtime.rs:1543–1544`, about 63 MiB each) and
   `mtp.2.confidence_head.proj` (`src/confidence.rs:116–117`). It also launches the first
   `ds_draft_attend`, `markov` and confidence-gate kernels (`draft.rs:155`, `confidence.rs:103`;
   the gate is active at `DS4_CONFIDENCE_THRESHOLD=0.4`).
5. **Drafter routed experts.** `moe::draft_forward` (`src/draft.rs:150`) touches the drafter's 384
   experts, which production does not pin: only `DS4_PIN_DRAFTS=1` pins them
   (`src/moe.rs:2513–2515`), and the production profile does not set it. Every expert the first
   proposals route to is a cache miss, uploaded from host into the LFU cache.
6. **Verification shapes.** These are `rows = 1 + k` with k ≤ 7 for `DS4_DRAFTER=code`.
   `begin_verify` (`src/model.rs:1482`, `src/attention.rs:1020`) is called, and
   `rt.verification = true` (`src/model.rs:1510`) selects the verification projection and MoE
   paths (`DS4_VERIFY_MX_TILES`). The forward produces multi-row logits from the `head.weight`
   GEMM with `rows` outputs (`src/batch.rs:960`) and multi-row sampling, then runs
   `finish_verify` and a multi-row DSpark observe. Each new row count is a new GEMM/MoE shape.
   With lazy CUDA module loading (`CUDA_MODULE_LOADING` is not set, so CUDA 12+ defaults to lazy),
   each kernel or template instantiation, and each cuBLAS kernel chosen for a new shape, is loaded
   on its first launch. New transient sizes are also first `cudaMalloc`s in the transient pool.
7. **Lookup-width verifications.** The first coding request verifies long prompt-lookup spans: the
   slot-batched log shows `speculative source=lookup rounds=18 proposed=988` for the first C1
   request. Adaptive lookup caps are 16, 64 and `DS4_LOOKUP_K`, all capped at `DS4_LOOKUP_K`
   (default 32, `src/prompt_lookup.rs`; the deployed compose sets 128). At the deployed setting
   the blocks reach 17, 65 and up to 129 rows (`begin_verify` allows at most `WINDOW + 1 = 129`). Random warm-up text
   never proposes these, so these shapes were first seen on a real request.

### 2c. First multi-session steps (4 and 6 clients)

8. **Grouped drafting.** `propose_many` with several requests (`src/model.rs:1453`) adds per-request
   slices, `copy_into` and the batch confidence budget (`src/draft.rs:205`, `allocate_batch_budget`
   when `DS4_CONFIDENCE_BATCH_DELTA` applies). The noise block has `Σ width` rows: up to 28 rows at
   4 clients and 42 at 6.
9. **Multi-item target forward.** `forward_batch` takes the multi-item path (`src/batch.rs:97–170`).
   Grouped decode attention runs with 4–6 spans in one launch (`attention::forward_group`,
   `src/attention.rs:2315`; `DS4_GROUP_ATTN/ROT/WIN`). The row-gathered logits input is a new
   `selected` buffer (`src/batch.rs:938`), and the vocabulary projection has `Σ rows` outputs.
   Dense and MoE shapes use 4–48 rows for learned rounds and about 100 rows when lookups mix in.
   The 64-row boundary changes the MoE graph eligibility, but MoE graphs are off
   (`DS4_MOE_CUDA_GRAPH=0`), and wide descriptor groups are passed inline
   (`native/moe.cu`, `DS4_MOE_INLINE_WIDE`).
10. **Transient pool growth** for each new row count (the same mechanism as item 6).

### Not first-shape costs (per request, so a warm-up cannot help)

- Per-session attention buffers: `state.picks`, `device_blocks` for contexts over 16,384, and the
  DSpark rings (`src/attention.rs:1802/1812`, `draft_attention.rs:239`).
- The prefix restore path (`restore_at`, `read_draft`, `DraftState::restore`). The warm-up must
  not touch the prefix tiers, so this path stays cold.
- MoE kernel scratch (`src/moe.rs:1376`). It only grows, and the 12,288-row prompt chunk already
  sized it beyond any decode need.

## 3. What was implemented

`DS4_WARMUP_DECODE` (default `1`, read only when `DS4_WARMUP=1`; `0` restores the prompt-only
warm-up exactly). The code is in `src/model.rs`, `Model::warm_up(max_seqs)` and its helpers:

1. **Boot prompt with the drafter on.** The same 24,776-token synthetic prompt (identical tokens,
   checked by a unit test) now runs with `limit = 256` instead of 2. Its final rows therefore
   capture features and run DSpark observe (items 1–3). Prompt failures stay fatal, as before.
2. **Single-client decode.** Drafter or lookup rounds continue until about 16 tokens are emitted
   (at most 64 steps; items 4–6). Then three steps run with a forced lookup proposal of 16, 64 and
   `DS4_LOOKUP_K` tokens, each capped at `DS4_LOOKUP_K` and skipped without prompt lookup. That is
   16 and 32 tokens at the default `DS4_LOOKUP_K=32`, and 16/64/128 tokens (17/65/129-row blocks)
   at the deployed 128 (item 7). The forced proposal is a new
   `Session::warm_proposal` field, which `step_batch` consumes in place of `PromptLookup::propose`
   (`src/model.rs:1165`). It is always empty outside the warm-up, so the cost is one empty-`Vec`
   take per decoding session per step.
3. **One concurrent wave of 6 sessions with staggered limits** (review fix; it replaced separate
   waves of 4 and 6, which needed 10 sequential prompts instead of 6). The size is clamped to
   `DS4_MAX_SEQS`: `serve` reads `Limits` before the warm-up and passes `limits.resident`.
   `warm_up_wave` returns `(sessions, long)` = (6, 4) at 6, (5, 4) at 5, (n, n) at 2–4 and nothing
   at 1 (unit test `decode_warm_up_wave_respects_the_resident_limit`). Each session gets a
   distinct 2,304-token random prompt (with margin above the indexer top-512 thresholds; see the
   limits below). One `step_batch` prefills all sessions. The next step forces a lookup proposal on
   every session: 16 tokens on the 4 long sessions (limit 18) and 8 on the short ones (limit 10,
   because `step_batch` trims the block to the remaining limit), about 84 rows. Drafter rounds
   follow. The two short sessions reach their limit after ~8 tokens, and the batch continues with
   4 rows for ~8 more. Items 8–10 are covered at both 6 and 4 sessions. Each loop is capped at
   `WARMUP_MAX_STEPS = 64` steps.
4. **No sessions left behind.** Every session is a local value, dropped on success and on any
   error. This is the same path as a cancelled request (KV, DSpark rings and per-session buffers are
   freed).
5. **Then the existing trim** (`DS4_WARMUP_TRIM`, default on) frees the idle transient buffers.
6. **Failures.** A decode warm-up error is logged as `warm-up ... decode failed (continuing without
   it): ...`, and boot continues. A single-client decode failure also skips the concurrent wave
   (logged), so the wave never runs on a possibly faulted context. A device synchronisation on both
   GPUs (`Runtime::debug_sync_force`) then checks the CUDA context, and the engine's `gpu_fault`
   state is checked as well. If either reports a fault, boot fails, because the engine could not
   serve anyway and the container restart policy takes over. The error message names
   `DS4_WARMUP_DECODE=0` as the escape hatch (boot with the prompt-only warm-up).
7. **Log lines:** `warm-up decode: 1 session at 24776 tokens, N tokens in S steps, T s`,
   `warm-up decode: 6 sessions (4 long) at 2304 tokens, up to 6 per step, N tokens in S steps, T s`
   (or `warm-up decode: no concurrent wave (DS4_MAX_SEQS=1)`), and the existing
   `warm-up: 24776 tokens in T s, X GiB of idle transients released`. The last line's total now
   includes the decode warm-up.

### How it bypasses the prefix store

All warm-up sessions run with `Model::warming = true`. `foreground_points` therefore returns no
checkpoints (`src/model.rs`, `foreground_points`). `start_request` then performs no `restore_at`
and no `read_draft` (`pos` stays 0), and `prefill_step` never reaches `store_prefill`, so no target
or DSpark snapshot is written to the RAM or disk tier. The warm-up never calls `finished_tool`
(idle tool prefill), `suspend` or `resume` (the swap store), and it never touches the API
scheduler's text cache.

### State a later request can see

- **Reset after the warm-up (also with `DS4_WARMUP_DECODE=0`, which otherwise matches the old
  prompt-only warm-up; these are counters and a cost model, so arithmetic is unaffected):** the
  adaptive draft cost profile (`adaptive_costs`, read only with
  `DS4_ADAPTIVE_DRAFT_BUDGET=1`), the target-batch metrics (`multi_target_passes`,
  `six_target_passes`, `peak_target_batch` via `batch::reset_target_batch_stats`) and the
  `DS4_STEP_TIMING` window. The home round-robin counter is restored around the concurrent waves,
  so under `DS4_HOMES=2` the first real request lands on the same home as with the prompt-only
  warm-up.
- **Changed and not reset (documented):**
  - The expert cache contents, LFU counters and clock. Drafter experts and the experts the
    synthetic prompts route to become resident. The prompt-only warm-up already mutated this same
    state. Decode computes every expert from a full slot, and a miss uploads the same bytes, so
    residency changes speed and eviction order, not arithmetic. The output-hash gate in section 5
    must confirm this.
  - The lazily uploaded dense weights. This is the intended effect, and the bytes are identical to
    a lazy upload.
  - The transient pool. It is trimmed afterwards, as before.
  - Rank shards. With `DS4_RANK_DROP=1` they are dropped at the first step without a prompt, which
    the prompt-only warm-up's decode step already did.
  - Host page cache (checkpoint, Engram).
  - Diagnostic counters for `DS4_TREE_PROBE` only.
  - About 11 `speculative source=...` log lines from the warm-up sessions.
- **Expected boot cost (estimate, not measured): more likely ~4–9 s** (reviewer's estimate,
  accepted). About 14k extra prompt tokens (6 × 2,304) take ~1.5–2 s, and roughly 40 decode steps
  take ~1–2 s. The dominant uncertain term is the drafter's 384 routed experts (~4.9 GB), loaded
  from the checkpoint on first use; they are probably not in page cache after a boot, so they come
  from NVMe. The remaining one-time dense-weight uploads are small by comparison. The target is
  under 10 s added. If it is exceeded, lower `WARMUP_CONCURRENT_PROMPT` or `WARMUP_WAVE_TOKENS`;
  the expert load is paid by the first real request otherwise.

### Not covered (left as is)

- **Indexer margin.** The decode indexer's top-512 path runs once `(pos + rows) / ratio > 512`,
  that is beyond 1,024 tokens for the ratio-2 layers (`src/attention.rs`, `source` and `select`).
  A 2,048-token prompt (the first version) crossed it only barely, so the wave now uses 2,304
  tokens. The candidate-block path (over 16,384 compressed rows) runs only in the single-client
  steps at 24.8k, not in the concurrent wave.
- **Output-lookup shapes.** `DS4_OUTPUT_LOOKUP=repeated` proposals of 12, 24 or 48 tokens (blocks
  of 13/25/49 rows) are not forced; only the prompt-lookup widths are.
- **The >512-row split** in `step_batch` (a step whose blocks exceed 512 rows runs as several
  forward groups) is not reached: the widest warm-up step is about 84 rows at six sessions and
  129 at one.
- **Thread.** The warm-up runs on the main thread before `serve` spawns the `inference` thread that
  serves requests. Per-thread CUDA state is therefore not warmed: the thread-local capture-stream
  table (`native/dense.cu:3`) and the error buffer. The device contexts, pools, caches and loaded
  modules are per process, so this should be negligible.
- Decode at contexts beyond 25k: the concurrent wave runs at about 2.3k context, and the
  single-client steps run at 24.8k.
- Swap suspend and resume, and prefix restore.
- `DS4_DECODE_PIPELINE` lanes (off in production).

## 4. Build and test evidence (CPU only)

- `cargo build --release --locked --features recipe-prefill,flashinfer-prefill`: `Finished`. The
  warning set is identical to `main` at `9a3ff68` (9 warnings, all in untouched code); there are
  no warnings in the files this branch touches.
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --no-run`: builds.
  Plain `cargo test --release --no-run` without features fails to link on `main` as well
  (undefined `ds_recipe_group_dev`, `ds_cold_*`; the `recipe-prefill` objects are missing). That
  failure is pre-existing and unrelated.
- CPU tests were run with `CUDA_VISIBLE_DEVICES=` (no device visible) and `--skip cuda`:
  `model::tests` (11 passed, 2 ignored GPU tests; the wave test includes `max_seqs = 3`), `model::prompt_lookup` (9),
  `model::batch::tests::target_input` (1), `api::` (18, including the scheduler tests) and
  `draft::confidence` (6 passed, 1 ignored).
- Not run, because they need GPUs: `model::tests::cuda_live_session_*`,
  `replay_prefix_matches_independent_physical_chunks`,
  `deferred_decoder_rebuilds_every_target_and_draft_checkpoint`,
  `model::batch::tests::cuda_mixed_requests_*`, `model::residual::tests::*` and every
  `attention`/`runtime`/`moe` CUDA test.

## 5. GPU validation plan

Build the candidate from this worktree, plus a control image built from its base commit (`main`
carries an unpromoted fence, so `latest` is not the same source):

```bash
cd /tmp/ds4-decode-warmup && docker build -t ds4-flash-rs:decode-warmup-20261205 .
git -C /home/theo/llm/custom-deepseek-4.1-flash-inference-engine worktree add /tmp/ds4-decode-warmup-base 9a3ff68
cd /tmp/ds4-decode-warmup-base && docker build -t ds4-flash-rs:decode-warmup-base-20261205 .
# Same-binary off switch (the harness override does not pass DS4_WARMUP_DECODE through):
cat > /tmp/warmup-decode-off.yml <<'EOF'
services:
  dsv41-flash-exl3:
    environment:
      DS4_WARMUP_DECODE: "0"
EOF
```

Arms, each a **fresh boot** with a fresh, isolated prefix tier (`server_up` wipes
`$OUT/prefix-scratch`), alternated A1, B1, C1, A2, B2, C2, A3, B3, C3 at 600 W per GPU:

- **A (off):** `DS4_IMAGE=ds4-flash-rs:decode-warmup-20261205`,
  `DS4_EXTRA_COMPOSE="-f /tmp/warmup-decode-off.yml"`
- **B (candidate):** `DS4_IMAGE=ds4-flash-rs:decode-warmup-20261205`
- **C (reference):** `DS4_IMAGE=ds4-flash-rs:latest`, as requested. Add the base image as well if
  B and A differ unexpectedly.

```bash
cd /tmp/ds4-decode-warmup
for run in 1 2 3; do
  for arm in A B C; do
    case $arm in
      A) img=ds4-flash-rs:decode-warmup-20261205; extra="-f /tmp/warmup-decode-off.yml";;
      B) img=ds4-flash-rs:decode-warmup-20261205; extra="";;
      C) img=ds4-flash-rs:latest; extra="";;
    esac
    DS4_BENCH_OUT=$PWD/benchmarks/harness/out/decode-warmup DS4_IMAGE=$img DS4_EXTRA_COMPOSE="$extra" \
      CLIENTS="1 4 6" WAVES=7 VARY=7 KEEP=1 \
      env -u SHELLOPTS bash benchmarks/harness/decode.sh warm-$arm$run
    docker logs -t dsv41-flash-exl3 > benchmarks/harness/out/decode-warmup/warm-$arm$run.ts.log 2>&1
    (cd /tmp/ds4-decode-warmup && env -u SHELLOPTS bash -c 'source benchmarks/harness/lib.sh; server_down')
  done
done
```

Metrics, per arm and boot:

1. **First-wave TTFT.** Take `rows[*].first_s` of wave 0 in `warm-<arm><n>-c1.jsonl` (the field
   the report calls TTFT), and likewise of wave 0 in `-c4`/`-c6`. With a fresh prefix tier, wave 0
   of C1 is a cold 25.6k prompt in every arm (about 2.3 s). Compare B with A on that cold baseline:
   the expected gain is limited to items 1–5 above. Also read the server log line
   `prefill tokens=25625 reused=0 seconds=` for the same request.
2. **First-wave decode.** Compare wave-0 `upstream_tok_s` and `whole_wave_tok_s` of c1/c4/c6 for
   B versus A, against the spread of the later waves. Per-token first-use costs (items 4–10) show
   up here, not in `first_s`.
3. **Bit-identical outputs, including wave 0.** For every `(wave, start_function)`,
   `content_sha256` and `reasoning_sha256` must match between A and B in every boot:

   ```bash
   python3 - A.jsonl B.jsonl <<'EOF'
   import json, sys
   def h(f): return {(w['wave'], r['start_function']): (r['content_sha256'], r['reasoning_sha256'])
                     for w in map(json.loads, open(f)) for r in w['rows']}
   a, b = h(sys.argv[1]), h(sys.argv[2]); bad = [k for k in a if k in b and a[k] != b[k]]
   print(f"identical {len(a) - len(bad)}/{len(a)}", bad)
   EOF
   ```

   Run it for `-c1`, `-c4` and `-c6`. `analysis/compare_outputs.py` covers only the non-warm-up
   waves. Hashes are expected to be stable across boots within each arm, as they were on
   2026-12-04.
4. **Boot time.** In `*.ts.log`, take the interval from the first log line to the `serving ...`
   line, and the `warm-up decode:` and `warm-up:` lines. Report the B − A delta (target < 10 s)
   and the boot VRAM: the free-VRAM samples just after `serving`, from `$OUT/*.vram`.
5. **Safety.** Check `xid_count` before and after each arm, and confirm the absence of any
   `warm-up ... failed` line. One B boot should also run with `DS4_MAX_SEQS=4` to confirm the log
   shows `4 sessions (4 long)`.

Gate for promotion: hashes identical A versus B for all waves; B's first-wave `first_s` and wave-0
decode rate no worse than A's (beyond the later-wave spread); boot delta under 10 s; no Xid or
warm-up failure. A meaningful TTFT comparison with vLLM also needs matched prefix state: either
both arms cold (reset vLLM's prefix cache) or both warm.
