# Release trace on the coding prime: the Xid 31 address was never mapped (2026-12-05)

Follows [the release trace report](release-trace-20261204.md). Question: with a dump that includes the faulting process's own `/proc/self/maps`, what kind of memory did the prompt-path `Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_READ` read?

## Reproducer and image

At 00:43 PST production `ds4-flash-rs:latest` faulted about 40 s into a cold six-client **404k coding** prime (`tools/six_streams.py --seed 26611502719397 --input 404000 --output 128`). It logged `Could not retire plain CUDA memory (drain device after stream-fence failure, error 700)` and Xid 31 on PCI `e1:00` (host GPU 1 = container device 0, the TP2 owner) at `0x7e56_8027a000`. Earlier faults were on `f1:00` (device 1, the peer). That run's artifacts are in `results/agents/vllm-gap-coding-20261205/native-coding-A1.*`.

The loop used the **native-only trace image** `ds4-flash-rs:release-trace-native-20261205` (`sha256:59ce67b9…`), built from branch `experiment/release-trace-native` (`15dbb10`). It is `main` with the v2 trace header but with the Rust-side traced wrappers reverted: the v2 image had gone 25 primes without a fault. The image records native device, pool and pinned-host calls, and the dump includes the live map and `/proc/self/maps`. Settings were production (compose identical to `models/dsv41-flash-rust.yml` apart from image, container name, prefix directory and `DS4_RELEASE_TRACE=1`). Each attempt started with a fresh empty prefix directory. Map snapshots were taken 30 s and 165 s into each prime. Runner: `results/agents/release-trace-coding-20261205/run-attempts.sh`.

| Attempt | Prime | Result |
|---|---:|---|
| coding-1 | 211.4 s | clean |
| coding-2 | 212.2 s | clean |
| coding-3 | (115.5 s, killed) | **fault**: Xid 31 at 00:58:33 on `f1:00` (container device 1, the peer), `GPC2 GPCCLIENT_T1_1`, `0x786f_95913000`, `FAULT_PDE ACCESS_TYPE_VIRT_READ`; worker `drain device after stream-fence failure, error 700`; trace dump with 20,493 entries (no ring wrap), 12,288 live ranges, 846 process mappings |

The coding prime has faulted in 2 of 4 cold primes (A1 on `latest`, coding-3 here). The essay prime faulted in 1 of 9, so the coding prime is the faster reproducer. Free VRAM fell below 1 GiB in every attempt (minimum 402 to 590 MiB on GPU 1 and 544 to 920 MiB on GPU 2, clean runs included), so the memory floor does not separate faulting runs from clean ones.

## Classification of `0x786f_95913000`

`python3 -I tools/match_release_trace.py coding-3.server.log 0x786f_95913000 --window 60` (output in `coding-3.match.txt`):

- **No traced allocation or release ever covered the address**, and nothing was live there at the dump.
- **It was not inside any mapping of the faulting process.** The nearest mapping below is `ld-linux-x86-64.so.2` (top `0x7854_2f86_5000`) and the nearest above is the stack (`0x7ffd_b05e_d000`). The address sits **109.6 GiB above `ld.so`**, the top of the process's top-down `mmap` area. The kernel places no `mmap` above that point without an address hint, so this address was never valid in this process. That rules out a freed device allocation (device VA stays reserved as `---p`), released pinned memory (`/dev/zero (deleted)` `rw-s`), this process's pageable checkpoint pages (`r--s /mnt/models/...`, which end at `0x7853_fc79_3000`), and a device VA reservation.
- **No pinned host memory was released at all.** The ring holds 49 `host_alloc` entries and **zero** `host_free` entries since process start. The pinned hot set, the embedding table, the staging slabs and the router buffers are all still allocated.
- Releases in the 2 s before the dump: plain workspace regrowth (`dense.cu:180` free / `dense.cu:478` malloc, 200 to 480 MiB, both devices), three peer-index mirror regrowths on device 1 (`attention_peer_index.cuh:60` free of 15 MiB then `:145` malloc of 16 MiB at the same address, 00:58:32.567, .883 and 33.209), and `cudaMemPoolTrimTo` calls that released nothing (reserved stayed at 69,524,783,104 bytes). All of these addresses are in the `0x77dd`–`0x77e4` device range, more than 540 GiB below the fault. The last traced call came 152 ms before the dump.
- Layout: the highest device reservation ends at `0x77e6_e000_0000`, so the fault is **546.8 GiB above the device region**. The 21:15:09 catch on 2026-12-04 was 434 GiB above its device region. The offset is not constant, so neither fault is a fixed displacement from one allocation.

### Cross-process coincidence

`cross-process-maps.txt` checks every recorded fault address against all 19 mid-prime map snapshots from other processes. `0x786f_95913000` falls inside **checkpoint shard 25 (`r--s`, offset `0x1e71_3000`) of coding-2, the process immediately before coding-3**, and inside shard 34 of `v4-prod-4`. The other three fault addresses each fall inside a checkpoint mapping, or once a `---p` reservation, of one unrelated snapshot. So any fault address lands in some other process's checkpoint region about once per 19 snapshots. This is expected: the checkpoint `mmap`s are most of the top 320 GiB of every layout, and ASLR moves that band around the `0x70`–`0x7f` range. The match with the immediately preceding process is therefore suggestive at about a 5 to 10% chance level, and it is **not evidence by itself**.

## Mechanism: what is established and what is not

Established: the prompt-path Xid is **not a use-after-free of any memory the process allocated**: not a device buffer, not an expert slot, not pinned host memory, and not a checkpoint page of this process. The address read by a kernel on device 1 was never mapped in the process. The fault therefore comes from a **bad pointer value**, either computed (a valid base plus an out-of-range offset) or loaded from memory that holds something other than a valid pointer. This also explains why no lifetime fence (scratch cache generations, the batched slot fence, the stream-fenced async slot retirement) has stopped the fault: there is no release to fence.

The faulting device differs between catches: device 1 (peer) on 2026-12-04 21:15 and here, device 0 (owner) on A1. Code that runs only on the peer (the peer index tile, `ds4_index_peer_tile`) is therefore unlikely to be the only cause, unless two different bugs are involved.

Candidates, in order of fit:

1. **Out-of-range index into a device or host base.** Fits the canonical, plausible high bits and the 434 to 547 GiB distance above the device region, which a 32-bit garbage index times a 64 to 256 byte stride would produce. Prompt-path kernels that read through device-resident indices or descriptors run on both GPUs: `recipe_rows` (`x[route.token * H]` from `RoutedRow`), `project`, `rotate_input` and `prepare_down` (`Job.expert` and `RoutedRow` pointers, the device-side descriptor builders `pd_scatter` and `build_decode_descriptors` also produce them), the index top-k (`select_tile`, `chronological_ids`, then KV gathers by pick), and `gather_embed` by token id. A descriptor count larger than the rows actually written (for example after a device-side scan or pad, `pd_pad`) would make a kernel read stale `RoutedRow` or `Job` entries.
2. **A stale pointer loaded from uninitialised memory.** The high 32 bits (`0x786f`) appear in no valid pointer of the faulting process but match coding-2's shard 25. This fits only if a descriptor or pointer buffer is read beyond what this process wrote, and if reused VRAM kept the previous process's bytes. It also requires that coding-2 stored checkpoint host pointers in device memory, and no such path was found: the checkpoint `parts` pointers are only DMA sources (`ds_moe_upload_parts`, `ds_moe_stage_full_fill`). It is the weaker candidate.

Ruled out by this dump: released pinned slabs (`moe.cu:829`, `recipe_prefill.cu:171/625`, no `host_free` at all), the embedding table and other mapped pinned buffers (still mapped), pageable checkpoint pages of this process, and evicted slots or plain scratch.

## Decision

No code change: the address cannot be attributed to an allocation or a release path, so there is no small fix that is clearly safe. Production (`latest`, `dc75087`) is unchanged.

**Next instrument (no source change):** (run on 2026-12-05 01:07–01:48: eight clean primes, no core; see [the core-dump follow-up](release-trace-core-20261205.md)) rerun the coding prime on this image with lightweight GPU core dumps (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1`, `CUDA_COREDUMP_FILE=/prefix/core.%p`). The core dump records the faulting kernel, PC and warp at the exception, without changing timing beforehand. Open it with `/usr/local/cuda/bin/cuda-gdb` (`target cudacore`) against the image's binary. Once the kernel is known, add bounds checks on that kernel's index and descriptor inputs (`token < rows`, `output < capacity`, `expert` inside a known slot or pinned range) behind a flag. A fallback is a per-stream ring of the last kernel launches (name and argument pointers) dumped with the release trace.

## Receipts

[`results/agents/release-trace-coding-20261205/`](../results/agents/release-trace-coding-20261205/): `run-attempts.sh` and `trace-native-compose.yml` (no secrets; the key is interpolated), `summary.log`, `runner.log`, and per attempt `*.server.log` (the dump is in `coding-3.server.log`), `*.xid`, `*.vram`, `*.timing`, `*-coding404k.{jsonl,err}`, plus `*.maps30` and `*.maps` (`coding-3.maps` is empty because the process was already gone at 165 s). Also `coding-3.match.txt` (matcher output) and `cross-process-maps.txt`.
