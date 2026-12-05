# GPU core dumps on the coding prime: eight clean primes, no core (2026-12-05)

Follows [the coding-prime catch](release-trace-coding-20261205.md), which showed that the prompt-path `Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_READ` reads an address that was never mapped in the process (a bad pointer value, not a use-after-free). Goal of this run: catch the fault with a GPU core dump to name the faulting kernel, instruction and operand.

## Setup

- Image `ds4-flash-rs:release-trace-native-20261205` (`15dbb10`, native-only release trace; the binary extracted from the image is byte-identical to `/tmp/ds4-trace-native-20261205/target/release/ds4-flash-rs`, sha256 `7e095f48…`). Production settings, `DS4_RELEASE_TRACE=1`, fresh empty prefix directory per attempt, map snapshots at 30 s and 165 s.
- Core-dump environment added to the compose file (`core-compose.yml`):
  `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, `CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory,skip_abort`, `CUDA_COREDUMP_FILE=/prefix/core.%h.%p`, `CUDA_COREDUMP_SHOW_PROGRESS=1`.
  Driver 615.71.09 / CUDA 13.5 no longer contains `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP` (absent from `libcuda.so.1`; it logs that `CU_COREDUMP_GENERATION_FLAGS` replaces the old lightweight attribute and that mixing them is undefined), so the lightweight dump was expressed as generation flags. Constant banks (kernel parameters) were kept on purpose.
- Reproducer: cold six-client 404k coding prime, `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`. Runner `run-attempts.sh` (copies any `core.*` from the prefix directory into the results directory before wiping it).

## Results

| Attempt | Prime (s) | Min free MiB GPU 1 / GPU 2 | Result |
|---|---:|---:|---|
| core-1 | 212.9 | 666 / 888 | clean |
| core-2 | 212.7 | 228 / 876 | clean |
| core-3 | 212.2 | 330 / 832 | clean |
| core-4 | 212.7 | 500 / 458 | clean |
| core-5 | 212.8 | 812 / 854 | clean |
| core-6 | 211.8 | 532 / 848 | clean |
| core-7 | 213.1 | 432 / 860 | clean |
| core-8 | 213.4 | 416 / 266 | clean |

No fault, no new Xid, no trace dump and no core file in eight attempts (01:07 to 01:48 PST). All 48 responses hashed identically across attempts (`1aaacc0f 8f09b580 5d7f1662 88a83d2a 5ce94bd7 a104425f`), and identically to clean attempts coding-1 and coding-2 of the earlier loop. Prime times match the earlier loop's clean attempts (211.4 / 212.2 s), so the trap handler that coredump mode installs did not visibly slow the prime.

The coding prime has now faulted in 2 of 12 cold primes (1 of 11 on this image). The earlier "about 50 %" estimate came from four primes. At a 1-in-6 rate, eight clean primes in a row have a probability of about 23 %, so this run does **not** show that coredump mode hides the fault. At the earlier 1-in-2 estimate the probability would be 0.4 %, so that estimate was too high.

## Pipeline check (deliberate fault)

To confirm that a fault in this container setup would have produced a usable core, a 10-line test kernel (`pipeline-check/fault.cu`) read `base[idx * 64]` with `idx = 0xF000_0000` from a valid 1 MiB `cudaMalloc` on host GPU 1, in a container from the same image, as uid 1000, with the same environment and bind mount:

- **With the core-dump environment:** the driver wrote `core.<host>.1` (466 KB) to the bind mount in under a second. `cuda-gdb` opened it (`target cudacore <file>`, not `-c`) and reported `CUDA Exception: Warp MMU Fault`, the kernel, file and line, grid/block, device `e1:00.0`, SM and warp, the disassembly at the PC and the registers (`pipeline-check/cuda-gdb.txt`). The kernel log showed **Xid 13 (`Graphics SM Warp Exception ... MMU Fault`) and Xid 43** instead of Xid 31, because the debugger trap handler catches the fault in the SM.
- **Without it:** the same kernel produced `Xid 31 ... GPCCLIENT_T1_0 faulted @ 0x7553_dba00000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ` and `an illegal memory access was encountered`. This is exactly the production signature. An out-of-range index from a valid device base therefore produces the observed fault class (here ~960 GiB past the base).
- **Trap for the next run:** with `skip_abort` the test program's `cudaDeviceSynchronize` returned **`no error`** after the dump. The kernel was killed, but the error was not reported to the application. In the engine this would hide error 700 and the release trace dump, and serving would continue on corrupt state. Drop `skip_abort` next time (the process then aborts after the GPU core is written; the core matters more than the trace dump), or use it only with an external watchdog that stops the container when a core appears.

The four test Xid lines (13, 13 and 43 at 01:48:39 with the core dump; 31 at 01:48:53 without; PCI `e1:00`) are deliberate. The kernel Xid count went from 7 to 11.

## Decision and next step

No core, no kernel named, no code change. Production (`latest`, `dc75087`) is unchanged.

Next: keep the same core-dump setup without `skip_abort` and run longer (at 1 in 6, about 17 primes give 95 % odds of a fault). If that is too slow, add the fallback from the previous report, a per-stream ring of the last kernel launches (name and pointer arguments) dumped with the release trace. It needs no debugger mode and also covers runs where the core is not written.

## Catch on 2026-12-05 06:44 PST: `sparse_mla_prefill_mg_kernel` read window indices that held LSE floats

The arena A/B session ([arena report](arena-ab-20261205.md)) runs every boot with the core-dump environment above, minus `skip_abort`. Its first control boot faulted: image `ds4-flash-rs:decode-arena-20261205` (`d5617b1`, arena flag set to `0`), production settings, cold six-client 404k coding prime, 130 s in. Six kernel lines `Xid 13 ... Graphics SM Warp Exception ... MMU Fault` appeared on `e1:00` (host GPU 1, container device 0, the owner), and the count went from 11 to 17. The prime client saw an incomplete stream. A 25 MB core was written (`/prefix/core.theo-linux-ai.62`, copied to `arena-ab-C1/`). The arm was retried; see the arena report.

`cuda-gdb -batch -ex 'target cudacore core.theo-linux-ai.62'` on the binary extracted from the image (byte-identical to the worktree build) gives:

- **Kernel:** `sparse_mla_prefill_mg_kernel<ModelType::DSV4, ComputeMode::BF16, 32, 64, 2>`, grid (256,1,1), block (384,1,1). This is the **32-head** launch, so it is head-parallel prompt attention (`DS4_HEAD_PARALLEL_PREFILL=1`). Its window-only (`launch_prefill_mg`, no compressed cache) form comes from `native/flash_mla.cu` via `ds4_attn_flash_heads_rot` in `native/attention.cu`. Block (16,0,0) on SM 26 (warps 0–3, the QK math warps) took `CUDA Exception: Warp MMU Fault`.
- **Instruction:** error PC `+17056`, `LDG.E R72,[R110.64+0x1c0]` (then `+0x1d0` … `+0x230`). This is `prefetch_kv_rope` reading the BF16 rope part (offset 448 = `0x1c0`) of a gathered window entry. The address is `UR18:UR19` (the `swa` page buffer, `0x7535_6f00_0000`) + `(idx >> 6) × 0x9200` (64 × 584) + `(idx & 63) × 0x240` + lane offset, where `idx = ib[qk_nb + gid]` is read from the index row.
- **The operand:** the address registers had been reused by the time of the dump. However, the same warps had already issued the next index loads (`LDG.E.CONSTANT R110,[R112.64+0x4]`, `mask0/mask1 = ib[qk_nb + tid*2 (+1)]`) from `ib = 0x7535_706f_4500`. That is block 16's index row at its second 64-entry tile (`ti = 1`). **Every loaded "index" is an FP32 bit pattern:** `0x40b7ccec` (5.74), `0x40d926d1` (6.79), `0x3f7a356a` (0.98), `0x40e6567e` (7.20), `0x3fda6e34` (1.71), `0x4020178a` (2.50), … (`cuda-gdb-indexrow.txt`). As an index, `0x40b7ccec` gives an address ~590 GiB past the buffer. That matches the earlier never-mapped catches, which were ~547 GiB above the device region; that distance is a float near 0.0075.
- **Why the row holds floats (source):** `launch_heads<NUM_HEADS>` passes `stride_out_lse = 64` to both `launch_prefill_mg` and `launch_prefill_mg_dual`, whatever the head count. The kernel writes `out_lse[s_i * stride_out_lse + h_start + h]`. `FlashWorkspace` sizes `lse` as `queries × heads` floats, and for `heads = 32` that is 256 × 32. The next slice is `swa_ids` (then `extra_ids`, `swa_len`, `extra_len`). Rows 128–255 of a 256-row tile therefore write their LSE into `swa_ids` rows 0–63, filling the first 32 entries of each 64-entry half-row. Row 161's 32 heads land exactly on block 16's window indices 64–95, the ones its warps loaded. The arithmetic matches the dump: `ib` sits `0x16f4500` past the page base. That is 194 window pages (37,376 B each, a ~12.3k-row chunk) + 16 MiB of `q`/`result` + 32 KiB `lse` + 16 rows × 512 B + 256 B for `ti = 1`. All slices are 256-B aligned, and the sum is exact.
- **Why it is rare:** `flash_indices` rewrites the rows before every tile, and the kernel reads them during the same launch. A fault needs a block in the upper half (rows 128–255) to finish and write its LSE before a block in the lower quarter (rows 0–63) has loaded that index tile. All rows do about the same work, so this needs a scheduling skew. That fits the observed rates (2 in 12 coding primes, timing-sensitive, hidden by the v2 trace wrappers) and the fact that it hits both GPUs (each runs a 32-head half). It cannot happen with 64-head attention (stride 64 = heads). A positive LSE read as an index gives a wild read (an Xid if unmapped, possibly **silently wrong attention** if it lands in mapped memory). A negative LSE becomes a masked entry (the index is `< 0`), which drops one window entry **without any error**.

**Kernel named; root cause identified with high confidence; not fixed here.** The fix is to pass the real head count as the LSE stride in `native/flash_mla.cu` (`NUM_HEADS` instead of `64`, in both launches), or to size the `lse` slice for 64 heads. Nothing reads `lse` after the launch (only `ds4_attn_flash_heads_rot` passes it), so the stride change is output-neutral for correct runs. Validation: a model-free test that runs the 32-head launch with a canary after `lse` and checks that `swa_ids` is unchanged, and then repeated cold coding primes (the 2-in-12 protocol). Recorded in TODO item 2. Files: `arena-ab-C1/` (`cuda-gdb.txt`, `cuda-gdb-errorpc.txt`, `cuda-gdb-dis.txt`, `cuda-gdb-r110.txt`, `cuda-gdb-idx.txt`, `cuda-gdb-indexrow.txt`, server log, meta, Xid lines, VRAM). The 25 MB core stays on disk, untracked: `results/agents/release-trace-core-20261205/arena-ab-C1/core.theo-linux-ai.62`.

## Receipts

[`results/agents/release-trace-core-20261205/`](../results/agents/release-trace-core-20261205/): `run-attempts.sh`, `core-compose.yml` (no secrets; the key is interpolated), `summary.log`, `runner.log`, per attempt `*.server.log`, `*.xid` (empty), `*.vram`, `*.timing`, `*.prefixls` (prefix directory listing before the wipe: no `core.*`), `*.maps30`, `*.maps`, `*-coding404k.{jsonl,err}`; `pipeline-check/` (`fault.cu`, `cuda-gdb.txt`, `xid.txt`).
