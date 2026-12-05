# Candidate r68 flag qualification: batched reclaim fence and decode warm-up promoted (2026-12-05)

TODO item 1, steps 3–6. This session qualifies the remaining performance flags of `candidate/r68` ([candidate doc](../../docs/candidate-r68-2026-12-05.md)) on GPUs 1 and 2. The baseline is production `ds4-flash-rs:tp2-r68-lse-fix-20261205` with `DS4_LAZY_CAPACITY=1`: coding ~299 tok/s, 25k C6 ~528 tok/s, cold 196k TTFT 16.2 s ([validation](lse-stride-fix-validation-20261205.md)).

**Outcome: `DS4_FREE_BATCH=1` and `DS4_WARMUP_DECODE=1` are promoted.**

- **`DS4_FREE_BATCH=1`** (one all-stream fence per idle-pool reclaim) won 3 of 3 A/B/A brackets on the six-stream 404k coding fixture: 313.6, 314.1 and 315.0 tok/s against neighbouring controls of 300.0–302.2 (+4.1 to +5.0 %). Host forward time fell from 73.7–73.9 to 70.5–70.9 ms per step. 25k C6 was +1.2 to +1.7 % and 400k essays +6.3 %. Outputs were identical in every arm, and expert fills per token were unchanged (×1.00 on coding, ×0.89–0.97 at 25k).
- **`DS4_WARMUP_DECODE=1`** passed its rule: boot +4.9 s (≤ 10 s) and identical hashes, including wave 0. As expected, its gain is within noise.
- **Not promoted:** `DS4_DRAFT_BATCH_SELECT=1` (flat: +0.5 / 0.0 %, `draft_ms` −0.15 ms), `DS4_SLOT_TABLE_BATCH=1` (flat: −0.1 / +0.1 %) and `DS4_PIN_DRAFTS=owner` (−3.4 to −3.6 %, target expert uploads +52 %).
- The decode arena stays off; it was rejected in [arena-ab](arena-ab-20261205.md).

A confirmation boot of the exact union (`DS4_FREE_BATCH=1 DS4_WARMUP_DECODE=1`) gave 312.7 tok/s, with outputs identical. No fault in 18 server boots: Xid count 17 → 17, no core, no fatal line, no scratch recovery, and no OOM beyond the controls' 2–3 recovered retry lines.

Production now runs `ds4-flash-rs:tp2-r68b-20261205` (= `latest`, `sha256:807e1f45…`, revision `4ce7554`) with `DS4_LAZY_CAPACITY=1 DS4_FREE_BATCH=1 DS4_WARMUP_DECODE=1`. `candidate/r68` is merged into `main`.

## Method

- **Image.** `ds4-flash-rs:candidate-r68-20261205` was built from `candidate/r68` at `4ce7554`. The binary sha256 is `50f9a17a…`, the same as the candidate doc's CPU build, and the image is `sha256:807e1f45…`. Two harness-only commits followed on the branch: `d67e938` copied the Round 68a `production.env` (`DS4_LAZY_CAPACITY=1`) into the candidate harness, and `30112b9` updated a README line. The binary is unchanged.
- **Harness.** The candidate worktree's harness (`/tmp/ds4-candidate-r68/benchmarks/harness`) was used, because only its `override.yml` forwards the new flags. Each boot recorded the container env (`<label>.env`). Every boot had `DS4_STEP_TIMING=1 DS4_MOE_STATS=1`, 600 W on GPUs 1 and 2, a fresh boot and an empty prefix tier. GPU core dumps were on with no `skip_abort` (`core-compose.yml`). `NO_RESTORE=1` was set; production was restored by `model-cli switch` at the end.
- **Pre-qualification GPU tests.** Production was stopped and GPUs 1 and 2 were idle. All passed (`gpu-tests.log`):
  - `cuda_batched_reclaim_waits_for_peer_side_stream`
  - `cuda_slot_table_batch_matches_host_map`
  - `peer_side_stream_reads` (plain-scratch and arena variants)
  - `cuda_flash_head_parallel_lse_leaves_window_indices_intact`
  - `cuda_flash_mla_matches_cpu_mean_and_scalar_attention`
  - `cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads`
- **Coding arm** (`arm.sh <label> coding`), on one boot:
  1. Cold six-client 404k coding prime: `six_streams.py --seed 26611502719397 --input 404000 --output 128`.
  2. `long_decode.py --histories results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 6`: one warm-up wave and six measured waves.
  3. 25k C6: `edit_scaling.py --clients 6 --waves 7 --vary 7` via `decode.sh SERVER=external`. Wave 0 is warm-up, and the mean covers waves 1–6.

  `/metrics` was saved after each phase. `decode_expert_fills` comes from the `decode_arena` block, which is reported because every arm sets `DS4_DECODE_ARENA=0`. Free VRAM was sampled every 2 s with timestamps and split by phase.
- **Arm settings.** Control P is the candidate image with `DS4_WARMUP_DECODE=0 DS4_DECODE_ARENA=0`, everything else production. Every X arm adds its flags to those two.
- **Order.**
  - Session 1, 11:12–12:55 PST: P1, X1, P2, X2, P3, X3, P4, X4.
  - Session 2, 12:57–14:14:
    - X5 and X5b: the union of the winners, which is `DS4_FREE_BATCH=1` alone. X3 did not raise fills, so there was no `SPIN_US=30` variant.
    - Controls P5 and P6.
    - NX: 400k needles with `FREE_BATCH`.
    - EP / EX: a 6 × 400k essay pair, control then `FREE_BATCH`.
    - W0 / W1: the warm-up pair.
  - F1, 14:16–14:29: the exact promoted union.
- **Gates.** These come from the [A/B/A protocol](alloc-flags-coding-20261205.md):
  - prime hashes equal the reference (`1aaacc0f 8f09b580 5d7f1662 88a83d2a 5ce94bd7 a104425f`);
  - coding `rows[*].sha256` equal the vllm-gap A1 hashes in all 7 waves;
  - the 25k content and reasoning hashes equal P1's;
  - the coding median beats both neighbouring controls;
  - 25k C6 is not more than ~3 % lower;
  - `decode_expert_fills` per token is ≤ 1.1× the controls;
  - no OOM failure, scratch recovery or Xid.

## Coding fixture (404k, six streams) and 25k C6

Coding: median `aggregate_decode_tok_s` over measured waves 1–6. Δ is against the two neighbouring controls, in order. Fills are coding-phase `decode_expert_fills` over 32,256 output tokens, against the neighbours' mean. Host ms are `step-timing` means within the coding window. Free VRAM is the minimum per phase, GPU 1 / GPU 2.

| Arm | Flags (beyond `WARMUP_DECODE=0 DECODE_ARENA=0`) | Prime s | Coding up / wall | Δ coding | 25k C6 | Δ 25k | Fills coding / 25k (× ctrl) | Draft / forward ms | Draft uploads / verify uploads per pass | Min free MiB prime · coding · 25k | OOM retry lines |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|
| P1 | control | 213.3 | 300.5 / 298.3 | | 510.9 | | 32,015 / 8,596 | 8.08 / 73.94 | 1.20 / 22.4 | 896/870 · 68/676 · 302/80 | 2 |
| X1 | `DRAFT_BATCH_SELECT=1` | 211.9 | 302.0 / 298.6 | +0.5 / 0.0 % | 519.3 | +1.6 / +0.3 % | ×1.03 / ×1.03 | **7.93** / 73.70 | 1.21 / 22.5 | 532/702 · 86/354 · 270/502 | 3 |
| P2 | control | 213.2 | 302.0 / 298.8 | | 517.5 | | 31,964 / 8,201 | 8.10 / 73.69 | 1.21 / 22.3 | 524/474 · 552/614 · 510/456 | 2 |
| X2 | `DRAFT_BATCH_SELECT=1 PIN_DRAFTS=owner` | 215.0 | **291.2** / 288.2 | −3.6 / −3.4 % | 511.8 | −1.1 / −0.8 % | **×1.46 / ×1.26** | 5.89 / **78.69** | **0.00 / 34.1** | 614/914 · 596/418 · 120/316 | 3 |
| P3 | control | 214.0 | 301.3 / 298.1 | | 516.0 | | 31,698 / 8,633 | 8.73 / 73.93 | 1.14 / 21.6 | 830/848 · 794/694 · 218/330 | 2 |
| X3 | `FREE_BATCH=1` | 212.9 | **313.6** / 310.3 | **+4.1 / +4.4 %** | 524.8 | +1.7 / +1.6 % | ×1.00 / ×0.93 | 7.78 / **70.87** | 1.20 / 22.0 | 108/942 · 718/718 · 66/470 | 2 |
| P4 | control | 211.8 | 300.5 / 298.2 | | 516.4 | | 32,376 / 8,366 | 8.14 / 73.86 | 1.22 / 22.2 | 292/750 · 86/834 · 52/352 | 3 |
| X4 | `SLOT_TABLE_BATCH=1` | 213.0 | 300.3 / 297.6 | −0.1 / +0.1 % (P4 / P5) | 514.3 | −0.4 / −0.8 % | ×1.01 / ×0.97 | 8.07 / 73.95 | 1.18 / 22.3 | 776/376 · 160/740 · 246/272 | 2 |
| *session 2* | | | | | | | | | | | |
| X5 | `FREE_BATCH=1` (union of winners) | 212.2 | **314.1** / 311.4 | **+4.5 / +4.7 %** (P4 / P5) | 525.0 | +1.7 / +1.2 % | ×1.00 / ×0.89 | 7.72 / **70.54** | 1.18 / 22.1 | 554/880 · 264/744 · 314/100 | 3 |
| P5 | control | 211.4 | 300.0 / 298.5 | | 518.7 | | 31,685 / 8,103 | 8.09 / 73.95 | 1.19 / 22.2 | 204/560 · 790/534 · 168/58 | 2 |
| X5b | `FREE_BATCH=1` | 212.9 | **315.0** / 311.2 | **+5.0 / +4.2 %** | 524.8 | +1.2 / +1.3 % | ×1.00 / ×0.97 | 7.70 / **70.45** | 1.20 / 22.4 | 516/626 · 520/472 · 356/112 | 2 |
| P6 | control | 212.9 | 302.2 / 298.8 | | 518.0 | | 32,293 / 8,022 | 8.06 / 73.77 | 1.19 / 22.5 | 526/884 · 618/800 · 258/422 | 3 |
| F1 | `FREE_BATCH=1 WARMUP_DECODE=1` (promoted union) | 212.4 | 312.7 / 310.1 | +4.2 / +3.5 % (P5 / P6) | 524.6 | +1.1 / +1.3 % | ×1.03 / ×0.94 | 7.79 / 70.88 | 1.28 / 22.7 | 262/806 · 322/654 · 472/210 | 2 |

- **Identity.** Every arm's prime matched the six reference hashes. Every coding wave matched A1 (42/42 per arm, warm-up wave included). The 25k content and reasoning hashes of all 42 rows (7 waves × 6) were identical to P1 in every arm.
- **Controls.** Coding 300.0–302.2 (mean 301.1, spread 0.7 %); 25k 510.9–518.7. Controls' fills were 0.98–1.00 per output token.
- **Sessions per step.** The rows per step were the same in every arm: 5.2 sessions per step and draft width 35.8.
- **OOM lines.** Every arm had two or three `MoE allocation OOM … recovery=retry` lines at the coding-to-25k transition, controls included. All recovered, with no `exhausted` line and no `scratch recovery` line.
- **Lowest free VRAM.** The lowest sample was 66 MiB (X3, GPU 1, 25k phase). Controls reached 52 MiB (P4) and 58 MiB (P5) in the same phase, so `DS4_FREE_BATCH` does not lower the floor.

## 400k gates for `DS4_FREE_BATCH=1`

| Boot | Setting | Result |
|---|---|---|
| NX | `FREE_BATCH=1` | Cold 400k needles (`needles.py --seed 4102 --words 127000`) **5/5**. Min free 658 / 560 MiB, no OOM line |
| EP | control | 6 × 400k essays (`long_ctx.sh WORDS=127000 WAVES=3`): prime 211.0 s, waves 185.5 / 191.7 / 182.5 tok/s (mean 186.6). Min free 102 / 374 MiB |
| EX | `FREE_BATCH=1` | Prime 210.6 s, waves **198.4 / 203.4 / 193.5** (mean 198.4, **+6.3 %**), all 18 essay outputs identical to EP (content and reasoning hashes per wave). Min free 126 / 294 MiB |

Neither essay boot logged an OOM or retry line.

## Decode warm-up (W0 against W1)

Each arm is one fresh boot followed by `decode.sh CLIENTS="1 4 6" WAVES=5 VARY=7` against the running server.

| | W0 `WARMUP_DECODE=0` | W1 `WARMUP_DECODE=1` |
|---|---:|---:|
| Boot, container start → `serving` (server log timestamps) | 43.3 s | 48.2 s (**+4.9 s**) |
| Boot, harness `compose up` → `serving` | 74 s | 79 s |
| Warm-up line | `24776 tokens in 3.3 s` | `24776 tokens in 7.6 s`; decode: 1 session 21 tokens 0.95 s, 6 sessions 78 tokens 3.39 s |
| C1 wave 0 `first_s` (cold 25.6k prompt) | 2.170 s | 2.222 s |
| Wave 0 upstream tok/s, c1 / c4 / c6 | 266.5 / 511.3 / 561.7 | 267.0 / 499.0 / 570.8 |
| Mean of waves 1–4, c1 / c4 / c6 | 309.4 / 533.3 / 538.8 | 312.9 / 529.8 / 536.9 |
| Hashes (`content_sha256`, `reasoning_sha256` per wave and start function, wave 0 included) | | **identical**: 5 + 20 + 30 rows |

The boot cost is ≤ 10 s and the outputs are identical, so the flag is accepted under the plan's rule. The first-wave gain is within noise, so the flag's value here is first-shape robustness rather than speed.

## Decisions

| Flag | Coding | 25k C6 | Other | Decision |
|---|---|---|---|---|
| **`DS4_FREE_BATCH=1`** | **+4.1 to +5.0 % in 3/3 brackets**, forward −3.0 to −3.4 ms per step | +1.2 to +1.7 % | fills ×1.00; 400k needles 5/5; 400k essays +6.3 %, identical; VRAM floors as controls | **Promoted** (Compose default 1) |
| **`DS4_WARMUP_DECODE=1`** | n/a (boot-time only) | n/a | boot +4.9 s, hashes identical incl. wave 0; F1 union 312.7 tok/s | **Promoted** (Compose default 1) |
| `DS4_DRAFT_BATCH_SELECT=1` | +0.5 / 0.0 % (302.0 vs 300.5 / 302.0) | +1.6 / +0.3 % | `draft_ms` −0.15 ms (8.08 / 8.10 → 7.93), identical outputs, fills ×1.03 | **Not promoted:** does not beat both controls. Lossless and harmless; the measured saving is a third of the 0.4–0.5 ms estimate |
| `DS4_PIN_DRAFTS=owner` (+ batch select) | **−3.6 / −3.4 %** | −1.1 / −0.8 % | drafter uploads 1.2 → 0 per pass and `draft_ms` −2.2 ms, but target verify uploads 22.4 → 34.1 per pass (+52 %), forward +4.8 ms, coding fills ×1.46 | **Rejected.** The 4.8 GiB pinned on device 1 costs the target more cache room than it saves the drafter. The 400k essay pair planned for it was skipped: it already fails the coding and fills gates, and pinning can only cost more at 400k |
| `DS4_SLOT_TABLE_BATCH=1` | −0.1 / +0.1 % | −0.4 / −0.8 % | identical, fills ×1.01 | **Not promoted** (flat, as estimated: ~0.1 ms) |
| `DS4_FREE_BATCH_SPIN_US=30` | not run | | X3 did not raise fills | n/a |
| `DS4_DECODE_ARENA` | not run (off in every arm) | | rejected in [arena-ab](arena-ab-20261205.md) | stays default-off |

**Expected and measured.** The acquisition note estimated that `DS4_FREE_BATCH` would save 4–7 ms per 404k step, or about two thirds of that with lazy capacity. The measurement is 3.0–3.4 ms of host forward time and +4–5 % throughput. The remaining step is ~70.5 ms host forward plus ~7.7 ms drafter plus 1.5 ms finish at 404k, against vLLM's 64–71 ms per step. Coding is now ~313 tok/s against vLLM's 430 (was 299).

## Promotion

1. `docker tag ds4-flash-rs:candidate-r68-20261205` as `ds4-flash-rs:tp2-r68b-20261205` and as `ds4-flash-rs:latest` (`sha256:807e1f45…`, revision `4ce7554`). The previous image `tp2-r68-lse-fix-20261205` (`sha256:0c7edefe…`) stays on disk for rollback.
2. `deploy/profiles/tp2-prefill.yml`:
   - the default image is `tp2-r68b-20261205`;
   - `DS4_FREE_BATCH: "${DS4_FREE_BATCH:-1}"` and `DS4_WARMUP_DECODE: "${DS4_WARMUP_DECODE:-1}"` are added.

   In the harness, `production.env` gains both flags, they are removed from `gen_override.py` EXTRA, and `override.yml` is regenerated.
3. `~/llm/model-cli/templates/models/dsv41-flash-rust.yml`: the image line, `DS4_FREE_BATCH: "1"` and `DS4_WARMUP_DECODE: "1"`. Then `model-cli sync` was run twice, followed by `model-cli switch dsv41-flash-rust`. The container serves on `ds4-flash-rs:tp2-r68b-20261205`.
   - Its env includes `DS4_FREE_ALL_DEVICES=1 DS4_FREE_BATCH=1 DS4_HEAD_PARALLEL_PREFILL=1 DS4_LAZY_CAPACITY=1 DS4_WARMUP=1 DS4_WARMUP_DECODE=1`.
   - The boot log shows both warm-up decode lines.
   - A smoke request returned `'r68b ok'` (`finish_reason=stop`).
   - The Xid count is still 17.
4. `candidate/r68` (plus the two harness commits) is merged into `main` with a real merge commit.
   - Code is identical to `candidate/r68`, and `grep -rn 'ds_slot_free_batch\|free_slots' native src tests` is empty.
   - Conflicts:
     - `gen_override.py` EXTRA: the union;
     - `docs/engine.md`: both sets of rows;
     - the LSE fix doc: main's validated status.
   - `main` builds (`build-main.log`, the same 9 warnings as before).
   - Rollback: revert the template's image and the two flags, then run `model-cli sync` twice and `model-cli switch dsv41-flash-rust`. Alternatively, set `DS4_FREE_BATCH=0` / `DS4_WARMUP_DECODE=0`. Both are runtime flags.

## Faults

None.

- 18 server boots with core dumps enabled, plus the GPU unit tests.
- Kernel Xid count: 17 at the start and 17 at the end.
- No `core.*` in any prefix tier, no fatal line (`error 700`, `terminating worker`, `illegal memory`, `Could not retire`, `LSE writes`, `Warp MMU`), and no `recovery=exhausted`.
- 13 more cold six-client 404k coding primes were all clean and hash-identical. That makes 30 clean primes since the LSE stride fix.

## Receipts

[`results/agents/candidate-r68-flags-20261205/`](../results/agents/candidate-r68-flags-20261205/):

- Builds and tests: `build.log`, `gpu-tests.sh` / `gpu-tests.log`, `build-main.log`.
- Runners: `arm.sh`, `session.sh`, `core-compose.yml`, `runner.log`, `summarize.py` → `summary.jsonl` (all coding arms).
- Per arm:
  - `.meta`: image ID, revision, Xid before and after, phase stamps, OOM, fatal and core counts;
  - `.env`: container env check;
  - `.vram`: timestamped;
  - `.metrics.jsonl`, `.metrics-{prime,coding,final}.json`;
  - `.server.log.gz`: timestamped, with `step-timing` and `moe pass=` census lines;
  - `.prefixls`, `.xid`.
- Workload outputs:
  - coding: `.prime.jsonl`, `.jsonl`, `-c6-25k-c6.jsonl`;
  - needles: `NX-needles-400k.jsonl`;
  - essays: `EP/EX-400k.jsonl`;
  - warm-up: `W0/W1-warm-c{1,4,6}.jsonl`.

The benchmark prefix tier (25 GiB) was deleted.
