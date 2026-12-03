# Round 54 tool-return checkpoint lookup

**Decision.** Keep round 43 as the default. The candidate cut median time to first output on returning Pi turns by 42–59%, and it changed greedy tool choices on both frozen workloads. The release qualification suite was deferred at the output-parity gate.

Round 54 tests a lookup that can reuse a previous turn's saved prefix after the next tool result extends the prompt. On branch `experiment/round54-prefix-discovery`, `DS4_PREFIX_DISCOVERY=1` remembers up to 64 recent foreground target keys and positions. For each incoming request, the engine checks the exact token prefix and the model’s cache namespace. With speculative decoding enabled, an additional lookup point also requires a valid matching draft payload. Regular checkpoint positions remain eligible, including after a restart. The experiment keeps the foreground save schedule, allocator, prefix waiting and production default intact. [Round 53 opportunity screen](../experiment-ledger.md#round-53-discovery-of-saved-checkpoints-on-later-pi-turns-2026-12-03)

## Workload and controls

Each cohort ran on three freshly started copies of one image with discovery off, on and off, in that order. Each boot started with an empty, private prefix cache. The client replayed the exact round 52 live Pi request bodies at their original offsets with temperature zero. Fourteen ordinary inputs included three whose source streams were interrupted. All 27 shared-reference inputs had complete source responses. We compared output fingerprints across all three boots for every request, and independently checked complete source responses. Six unrelated cold prompts followed each replay.

The two RTX PRO 6000 inference cards ran at 600 W. Both controls and the candidate used plain scratch, a 4 GiB expert reserve per GPU, large scratch preflight with a 256 MiB cutoff and a 512 MiB target, a 10 s native prefix wait, and identical restore instrumentation. The wider expert reserve allowed a comparison on the pressure window that had stopped the 2 GiB live ordinary session. Round 43 serves with 1 GiB. Tests monitored GPU ownership, host memory, physical GPU free memory, worker restarts and kernel Xids. The original container and its configuration were verified after every measured boot.

Time to first output ends at the first streamed text, reasoning or tool event. The returning-turn median excludes the first request in each of the three agent sessions. Cohort elapsed time runs from the fixed arrival schedule's origin through the last completed response. A changed model reply does not alter subsequent frozen requests. An enabled replay can therefore establish per-request latency and output differences. Its elapsed time also depends on any change in the amount of generated text.

## Measured results

| Workload and lookup | Returning turns, median first output | Last completion | Reused input rows | Restored RAM / disk (MiB) | Unrelated cold probes, median first output | Sampled replay GPU free floor (MiB, host 1 / 2) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary, off before | 1.277 s | 83.12 s | 0 | 0.0 / 0.0 | 0.545 s | 3,478 / 4,084 |
| Ordinary, on | 0.716 s | 72.58 s | 34,048 | 116.8 / 0.0 | 0.562 s | 4,096 / 4,076 |
| Ordinary, off after | 1.229 s | 82.07 s | 0 | 0.0 / 0.0 | 0.535 s | 4,028 / 4,080 |
| Reference, off before | 1.722 s | 183.93 s | 1,363,968 | 2,467.1 / 0.0 | 0.521 s | 2,786 / 3,568 |
| Reference, on | 0.707 s | 161.98 s | 1,538,944 | 2,765.8 / 0.0 | 0.526 s | 3,658 / 4,012 |
| Reference, off after | 1.726 s | 184.30 s | 1,363,968 | 2,467.1 / 0.0 | 0.529 s | 1,796 / 4,002 |

**Ordinary turns.** Discovery found a longer prefix than both controls on 11 of 14 requests. Returning turns reached first output 41.7–43.9% sooner than their respective controls, comparing cohort medians. The controls agreed on 14 of 14 responses. The enabled arm matched 9 against the first control and 9 against the last. The boots generated 14,906 / 13,407 / 14,906 completion tokens.

**Reference turns.** Discovery found a longer prefix than both controls on 23 of 27 requests. Returning turns reached first output 58.9–59.1% sooner than their respective controls, comparing cohort medians. The controls agreed on 25 of 27 responses. The enabled arm matched 3 against the first control and 3 against the last. The boots generated 28,573 / 27,929 / 28,546 completion tokens.

Both cohorts used fixed arrival times. Times and token totals describe these specific runs. The replay does not grade alternative edits by executing them. The per-request receipts include prompt length, actual restore point and tier, visible and reasoning hashes, parsed tool-call fingerprints, finish reason and usage. [Machine-readable receipts](../results/agents/round54-prefix-discovery.json)

## What changed in the responses

Five ordinary responses changed with discovery (sequences 4, 9, 11, 12 and 13). Both controls agreed on all 14, including the three interrupted in the source capture. All five changed their parsed tool calls. On the second `flags.go` turn, for example, the candidate switched its third call from reading a file directly to a shell command that read it and also queried the Go version. A `variant.go` turn switched from running tests to editing. The ordinary controls reproduced all 11 complete source responses.

On shared-reference edits, 23 of the 25 responses with matching control fingerprints changed with discovery. Ten had different parsed tool calls. Restricting the comparison further to the 24 turns where the controls also restored the same number of rows leaves 22 changed responses. All 22 reused a longer prefix than either control and nine changed their tool calls. On the eighth `flags.go` turn, the controls called a shell tool and the candidate ended with a final message. The first control, discovery and last control matched 21 / 5 / 19 of the 27 original source fingerprints. In the two controls, reference requests 1 and 3 traded places as the request that restored 49,152 rows and the request that started cold.

All six unrelated prompts reproduced their greedy fingerprints on all six boots. Each missed the prefix cache and restored zero bytes. The three ordinary probe medians were 545 / 562 / 535 ms and the three shared-reference probe medians were 521 / 526 / 529 ms. Six observations per boot give limited precision for estimating miss overhead.

## Single-client control

We replayed just the original first and second `flags.go` requests back to back, on three more fresh boots in off / on / off order. Peak concurrency was one. The second request started within 0.18 ms of the first stream ending on all three boots. Both requests bypassed the native wait. The first response matched the source and both ordinary controls on every boot.

| Second request, 1,839 prompt tokens | Off before | Discovery | Off after |
|---|---:|---:|---:|
| Restored input tokens | 0 | 1,600 | 0 |
| First output | 0.919 s | 0.819 s | 0.922 s |
| Generated tokens | 104 | 110 | 104 |

The two control responses matched each other and the original. Discovery retrieved both images from RAM and reproduced the same tool change as the ordinary concurrent replay, including the extra Go version query. Visible content and reasoning fingerprints matched on this request. Parsed tool names, arguments and output length differed. This isolates a reproducible tool fork with one client and no wait.

## Checkpoint contents

For the first two ordinary `flags.go` turns, we verified each exact target and drafter key, embedded position, payload size and SHA-256. All three runs and the original round 52 capture agreed byte for byte at 1,600 tokens. All three runs also used the same keys for the next common 1,792-token checkpoint. The later payloads from the two controls were identical. Discovery differed from them in 39 of 40 target sliding windows, all eight packed source components and all three drafter windows. Here 1,600 and 1,792 are saved positions within the 1,648- and 1,839-token requests.

The discovery run preserved all packed rows from its 1,600-token checkpoint. In both controls, recomputing the same early tokens as part of the 1,792-token prefill produced different values. At layer 20, all 1,600 earlier KV rows and 1,599 of the corresponding index rows changed. At byte offset 562 of layer 20’s packed KV row zero, the BF16 word was `0xbcea` (−0.028564453125) in both cold 1,792-token checkpoints and `0xbce9` (−0.0284423828125) in the resumed checkpoint. The private receipt `quality/bf16-sample.json` records all six observations, their encoding and parent payload checksums. The divergence already exists in numerical model state before the affected response is generated. Every one of the twelve target and drafter payload hashes in the single-client comparison reproduced its counterpart in the ordinary replay. The first responsible operation and the resulting logit differences still need to be measured.

## Provenance

The opt-in code is on `experiment/round54-prefix-discovery` at `7396872a54fccd1dd2e59d5a2ea103ee89ae4779`. All measured arms used image `ds4-flash-rs:r54-prefix-discovery` (`sha256:afd0bd0f6be9fb6d602c6653e89179f66995e738689cd3e950502eee6565220d`), binary SHA-256 `d5facc4d1446ba431aabd032291f71565f6f678f9d9d4c5bc1002a30d7b556a1`. The Rust host suite passed 133 tests, with 54 ignored, and the Python suite passed 25. The first attempted launch exited before accepting a request because the executable lacked permission for the service UID. The measured image includes the executable-mode correction. That startup has its own receipt.

All nine measured boots completed without a memory-guard stop, worker restart or new GPU Xid. After the final boot the original round 43 container was healthy and returned the expected answer through both native and LiteLLM endpoints. The deployment template pins `ds4-flash-rs:tp2-round43-20261202`. That tag and `ds4-flash-rs:latest` both resolve to image `sha256:e11549c6be62aeee9f2b26f725ed15c2a2c464b79f56b48afb434d5b718f1588`.

Private run manifests, raw frozen-replay and isolated streams, hashes and comparison scripts are archived under `~/.cache/ds4-flash-rs/profiles/round54-prefix-discovery-20261203/`. Public receipts include digest and component comparisons. The runtime KV payloads are excluded from the archive. In the archive, `python3 -B publish.py full /tmp/round54-receipts.json` rebuilds the public packet on this host.
