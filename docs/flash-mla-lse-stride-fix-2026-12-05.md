# FlashInfer prompt-attention LSE stride fix (2026-12-05)

Root-cause fix for the prompt-path `Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_READ` that the 2026-12-05 GPU core named ([core report](../benchmarks/reports/release-trace-core-20261205.md#catch-on-2026-12-05-0644-pst-sparse_mla_prefill_mg_kernel-read-window-indices-that-held-lse-floats), TODO item 2). Branch `fix/flash-mla-lse-stride`, based on the production line `prod/drop-slot-fence` (`ccd79c8`). Status: **validated and promoted 2026-12-05** (image `ds4-flash-rs:tp2-r68-lse-fix-20261205` = `latest`). The canary fails on the old code and passes on the fix. 17 of 17 cold coding primes were clean and hash-identical, and the bit-identity, needle and performance gates passed; see the [validation report](../benchmarks/reports/lse-stride-fix-validation-20261205.md). The plan below is kept as written.

## Diagnosis, checked against the source

**Writer.** FlashInfer's MG prefill kernels (`include/flashinfer/attention/sparse_mla_sm120/prefill_mg_kernel.cuh`, lines 387, 1141 and 2120 at `946200de`) write
`out_lse[s_i * cold.stride_out_lse + h_start + h]` for every row `s_i` of the launch and every head of the launch (`h_start + h < NUM_HEADS`). They never read `out_lse`; the sink correction of the output is computed from shared memory. `PrefillColdParams` documents `stride_out_lse` as the row stride in elements.

**Old caller.** `native/flash_mla.cu` `launch_heads<NUM_HEADS>` passed `stride_out_lse = 64` to both `launch_prefill_mg` (window only) and `launch_prefill_mg_dual` (window plus compressed cache), for both `NUM_HEADS = 64` and `32`.

**Workspace.** `native/attention_flash.cuh` `FlashWorkspace(pos, batch, compressed_rows, width, heads)` lays out 256-byte aligned slices in this order: `swa` pages, `compressed` pages, `q` and `result` (`queries * heads * 512` BF16 each), **`lse` (`queries * heads` floats)**, **`swa_ids` (`queries * 128` ints)**, `extra_ids`, `swa_len`, `extra_len`, with `queries = min(batch, 256)` (`flash_tile`). `ds4_attn_flash_heads_rot` runs one launch per 256-row tile: `flash_indices` rewrites `swa_ids`/`extra_ids` for the tile, then the FlashInfer launch reads them.

**Overlap arithmetic (32 heads, stride 64).** The launch writes LSE floats `[0, (rows - 1) * 64 + 32)`. The slice holds `ceil(queries * 32 * 4 / 256) * 64` floats.

- Full tile (`queries = rows = 256`): slice 8192 floats, writes up to 16,351. Row `s` overflows when `s * 64 + h >= 8192`, i.e. **rows 128–255**. Overflow float `k = s * 64 + h - 8192` is `swa_ids` int `k`, which is window-index row `(s - 128) / 2`, column `((s - 128) % 2) * 64 + h`. So rows 128–255 write columns 0–31 and 64–95 of index rows 0–63. Row 161 lands on row 16, columns 64–95: exactly the entries block 16 loaded in the core (`ti = 1`).
- Short calls (`batch < 256`, `queries = rows = batch`): slice `ceil(batch / 2) * 64` floats, writes `(batch - 1) * 64 + 32`. That overflows for **every `batch >= 2`** (the upper half of the rows). The last tile of a long prompt (`batch % 256` rows with `queries = 256`) overflows only if it has more than 128 rows.
- The overflow is at most `32 * queries - 32` floats, always inside `swa_ids` (`128 * queries` ints). It never reaches `extra_ids`, so only window indices are corrupted, in both the window-only and the dual launch.
- 64 heads: slice `queries * 64` floats, writes `rows * 64`. Never overlaps. Plain (non head-parallel) prompt attention is unaffected.

**Core cross-check.** `ib - swa = 0x16f4500 = 24,069,376` bytes = 194 window pages (`194 * 64 * 584 = 7,250,944`) + `q`/`result` (`2 * 256 * 32 * 512 * 2 = 16,777,216`) + `lse` (`256 * 32 * 4 = 32,768`) + 16 index rows (`16 * 128 * 4 = 8,192`) + 64 entries (`256`). The loaded "indices" are FP32 bit patterns of LSE values (log2 units: 5.74, 6.79, 0.98, ...).

**Who runs it.** `DS4_HEAD_PARALLEL_PREFILL=1` (set in the production template `dsv41-flash-rust.yml` and in `compose.yml`) runs the owner's 32 heads through `ds4_attn_flash_heads_rot` and the peer's 32 heads through `ds4_attn_flash_peer_rot`, each with its own `FlashWorkspace(..., 32)`. Both launches carry the bug, which is why both GPUs have faulted.

**Why it is intermittent.** The LSE store happens at the end of a block's work; index loads happen during it. A fault needs block `s` (128–255) to store its LSE before block `(s - 128) / 2` (0–63) has loaded index columns 0–31 or 64–95 of its row. With 256 equal-work blocks of which most are resident at once, the low blocks normally finish their loads first; only a scheduling skew (other streams' kernels on the SMs, peer copies, late block dispatch) reverses the order. The corruption itself is deterministic, but `flash_indices` rewrites the rows before every tile, so stale values never survive to the next launch. A positive LSE read as an index addresses hundreds of GiB past the page buffer (Xid 31 if unmapped, silently wrong attention if mapped); a negative LSE is a masked (`< 0`) entry and silently drops a window key. Observed: 2 faults in 14 coding primes plus the arena-ab-C1 core (3 in 15). The v2 trace image's extra host work plausibly shifted that timing.

## Fix

`native/flash_mla.cu`: `lse_stride(heads) = heads`, passed as `stride_out_lse` in both launches. FlashInfer's contract allows any stride (a column slice of a wider buffer is legal), so the correct choice is the one that matches the caller's slice, which is sized `queries * heads`. Sizing the slice for 64 heads instead would also be safe but wastes memory and keeps a mismatch to forget.

Guard: `ds4_flash_lse_floats(rows, heads)` (exported by `flash_mla.cu`, computed from the same `lse_stride`) gives the launch's LSE footprint. `ds4_attn_flash_heads_rot` refuses a launch whose footprint would reach `swa_ids` (`cudaErrorInvalidValue` plus a stderr line), so a future stride or layout change fails loudly instead of corrupting indices. `ds4_attn_flash_lse_layout` is a host-only probe of the slice offsets and the largest LSE write end for the tests.

## Why outputs stay bit-identical for non-faulting runs

- 64-head launches: the stride argument is still 64. No change.
- 32-head launches: nothing reads `lse` after the launch (only `ds4_attn_flash_heads_rot` passes it, and no merge consumes it; the two head halves produce disjoint output heads, and `ds4_attn_merge` belongs to the separate context-parallel path). The kernel never reads `out_lse`. The fix moves the LSE of rows 128–255 (or the upper half of a short call) from `swa_ids` back into the `lse` slice and leaves the output computation unchanged.
- The only output change is for runs in which a block read an overwritten index before `flash_indices` restored it. A positive value faults or reads garbage; a negative value silently drops a window key. Those outputs were wrong. Hash comparison against `latest` therefore also tests for silent drops: any hash change on a prompt that used to hash stably must be investigated, not assumed to be the fix.

## Tests

- `flash_lse_writes_stay_below_window_indices` (CPU): for `heads` 32 and 64, three `(pos, compressed_rows, width)` cases and every `batch` in `1..=12288`, the LSE write end over all tiles stays at or below `swa_ids`. It also recomputes the old stride-64 footprint and asserts it overlapped in exactly the 3 × 12,287 32-head calls with `batch >= 2` and never for 64 heads. Mutation check: with `lse_stride` forced back to 64 the test fails.
- `cuda_flash_head_parallel_lse_leaves_window_indices_intact` (ignored, `DS4_TEST_DEVICE`): model-free. Fills the workspace with `0xff`, builds window pages and runs the 32-head launch for `(pos, batch)` = (300, 256), (0, 5), (371, 200). It checks that every window-index entry still equals what `flash_indices` wrote, that every LSE of the tile is finite (it was NaN), and that the output is finite. The overwrite is deterministic, so on the old code this test fails on every run, without needing the race.

## GPU validation plan

Run in this order on the image built from this commit, production settings (`DS4_HEAD_PARALLEL_PREFILL=1`), with the core-dump environment from the core report (without `skip_abort`):

1. `DS4_TEST_DEVICE=<n> cargo test --release --locked --features recipe-prefill,flashinfer-prefill -- --ignored cuda_flash_head_parallel_lse cuda_flash_mla_matches_cpu_mean` (the second confirms 64-head parity unchanged).
2. Fault reproducer: `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`, cold (fresh prefix tier, fresh boot), **at least 10 primes**, ideally 17+. Unfixed rate is 3 in 15 (2 in 14 coding primes plus the arena-ab-C1 fault): 10 clean primes have ~11% probability by chance at that rate, 17 about 2%. Any Xid, `error 700` or core stops the loop.
3. Bit-identity against `latest`: compare `rows[*].sha256` of the coding prime (reference hashes `1aaacc0f 8f09b580 5d7f1662 88a83d2a 5ce94bd7 a104425f`), a 25k C6 wave and a cold 196k prompt. A mismatch means either `latest` silently dropped keys on that prompt or the fix changed something unexpected; rerun `latest` on the same prompt to tell them apart.
4. The 400k and 100k needle gates (`tools/needles.py`), no new Xids.
5. If time allows, the quality probe (GSM8K-200, HumanEval-164) against the recorded `latest` scores.

Promotion: same image as production otherwise, so a pass in steps 2–4 can replace `latest`. The candidate branch `candidate/r68` takes the commit cleanly (checked with `git apply --check --3way`).
