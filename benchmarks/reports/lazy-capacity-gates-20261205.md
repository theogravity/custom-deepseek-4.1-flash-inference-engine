# `DS4_LAZY_CAPACITY=1` promotion gates on `latest`: all pass (2026-12-05)

TODO item 1, step 3, promotion gates for the [allocator-flag winner](alloc-flags-coding-20261205.md). That run measured lazy capacity at +5.5 to +8.5% on the 404k coding fixture and +4.1 to +5.9% on 25k C6, with identical outputs. Free VRAM in the 25k phase fell to 18–94 MiB, so the memory gates had to be run before promotion.

**Candidate order.** The [arena A/B](arena-ab-20261205.md) found no winning arena setting. That decided the order:

1. lazy capacity on `latest` (deployable today), gated here;
2. the arena, which needs a fence-free rebuild;
3. arena plus lazy, which was not separable from lazy alone.

**Answer: `DS4_LAZY_CAPACITY=1` on `latest` passes every gate.**

| Gate | Result |
|---|---|
| Cold 400k needles | 5/5 |
| `mixed.sh` (3 × 6 × 100k decode waves, then 6 × 400k prompts and a decode wave) | completed, outputs identical to a control, faster |
| 400k essay A/B/A | +7 to +10%, outputs identical to a control |
| Essay → 6 × 100k out-of-memory check | clean |

Across all eight boots:

- No `out of memory`, no `recovery=exhausted`, no request error, no CUDA error, no core and no Xid (count 17 throughout).
- The lowest free VRAM was 156 MiB on GPU 1, in the lazy essay arm. The control essay arm in the same session reached 144 MiB.
- The fallback `DS4_LAZY_CAPACITY=1 DS4_POOL_CLASSES=2` was not needed.

**Recommendation: promote `DS4_LAZY_CAPACITY=1` on the current production image.** The exact changes are listed at the end and were **not** applied.

## Method

- **Image.** `ds4-flash-rs:latest` = `ds4-flash-rs:tp2-peer-cache-fence-20261204` (`dc75087`, `sha256:e5e1c374…`), the image the production template runs. Harness `production.env`, `NO_RESTORE=1`, 600 W on GPUs 1 and 2. Every arm was a fresh boot with an empty prefix tier and GPU core dumps on (no `skip_abort`; `/tmp/ds4-arena-ab-core.yml`, copy in `arena-ab-20261205/core-compose.yml`). The candidate adds `DS4_LAZY_CAPACITY=1`, confirmed in the container by `<label>.env`.
- **Runner.** `gate-arm.sh <label> <kind> [ENV=VAL]` wraps the harness drivers. It samples free VRAM every 2 s and native `/metrics` every 30 s. Afterwards it counts OOM, recovery and fatal lines in the server log and the kernel Xid lines, and copies any GPU core. `session.sh` stops the session on any fault.
- **Order (08:01–08:51 PST):**

  | Arm | Gate | Lazy | Workload |
  |---|---|---|---|
  | N1 | needles | on | `tools/needles.py --seed 4102 --words 127000`, as `quality.sh` runs it; 2k-token rerun only on misses |
  | M0 | mixed | off | `SEED=7120501` |
  | M1 | mixed | on | same seed |
  | EC1 | essay | off | `long_ctx.sh`, `WORDS=127000 WAVES=3`, seed 4242 |
  | EL | essay | on | same |
  | EC2 | essay | off | same |
  | O1 | OOM check | on | `long_ctx.sh`, `SAMPLE=1 WORDS=32000 WAVES=1` |
  | M0b | mixed | off | same seed; a second control, see below |

## Results

| Arm | Gate | Lazy | Prime s | Decode tok/s (per wave) | Outputs | Min free MiB GPU 1 / 2 | OOM retry lines | Faults |
|---|---|---|---:|---|---|---|---:|---|
| N1 | 400k needles (cold) | on | — | 35.3–36.0 s per request | **5/5 hits** at depths 0.05–0.95 | 1058 / 708 | 0 | none |
| M0 | mixed | off | 48.7 / 211.7 | 100k 198.2 / 186.1 / 183.6; 400k 173.6 | stream 0 differs from M1 and M0b in every 100k wave | 370 / 308 | 2 | none |
| M1 | mixed | **on** | 48.8 / 211.9 | 100k **198.0 / 201.4 / 207.4**; 400k **185.8** | = M0b in all 18 + 6 streams | 440 / 604 | 2 | none |
| M0b | mixed (repeat) | off | 48.9 / 211.9 | 100k 203.3 / 192.4 / 193.2; 400k 178.0 | = M1 | 796 / 564 | 2 | none |
| EC1 | 400k essay | off | 211.2 | 176.4 / 172.3 / 168.9 (mean 172.5) | wave 3 differs from EC2 and EL | 596 / 484 | 0 | none |
| EL | 400k essay | **on** | 211.4 | **190.7 / 186.6 / 193.5 (mean 190.3)** | = EC2 in all three waves | 156 / 490 | 0 | none |
| EC2 | 400k essay | off | 211.7 | 181.2 / 166.2 / 186.3 (mean 177.9) | = EL | 144 / 702 | 0 | none |
| O1 | essay → 6 × 100k | on | 48.3 | 203.2 | 6/6 complete, 4,800 tokens | 1002 / 984 | 2 | none |

- **Output identity.** Two control boots of the same workload are not always identical: wave 3 of EC1 and stream 0 of M0 differ from their repeat controls. In each case the lazy arm matched the other control exactly. Lazy capacity therefore changed no output relative to a control, and the run-to-run difference exists without the flag. All primes matched (digest `63eb291e`), and every response ran to its token budget.
- **400k essay.** Lazy +10.3% / +7.0% against EC1 / EC2 (mean over three waves). Round 35 measured this flag as flat (+1%) on essays under an older image. The step is now more host-bound, so the coding-fixture mechanism also shows here.
- **Mixed.** Against M0 / M0b, lazy was −0.1% / −2.6% on 100k wave 1 (the post-prime wave), +4.7% to +13% on waves 2 and 3, and +7.0% / +4.4% on the 400k wave. M0b ran after the essays, so this is not a strict bracket, but no metric regressed.
- **Memory.** The lowest free VRAM in any gate was 156 MiB (EL, GPU 1), against 144 MiB for EC2. The 25k-after-404k-coding minimum of 18–94 MiB measured in the allocator-flag run was not reproduced by these workloads. That earlier run also had no failures; the pool's OOM retry recovered.
- **Retries.** Every 100k-after-prime boot logged the same two `MoE allocation OOM resource=pooled-scratch … recovery=retry` lines in both arms; the needle and essay arms logged none.

## Gates

| Gate | Criterion | Result |
|---|---|---|
| 400k needle retrieval | 5/5, no error | **pass** (5/5, min free 708 MiB) |
| `mixed.sh` | no `cudaMalloc … out of memory`, request error, scratch-recovery storm or Xid; no regression | **pass** (0 errors, 2 retry lines like both controls, outputs = control, +4 to +7% at 400k) |
| 400k essay A/B/A | no regression; outputs identical | **pass** (+7.0 / +10.3%, all waves = EC2) |
| Essay → 6 × 100k OOM check | all six 100k prompts complete, no OOM | **pass** (prime 48.3 s, 203.2 tok/s, min free 984 MiB) |
| Faults | no Xid, no CUDA error, no core | **pass** (Xid 17 → 17 in all eight boots; `cores_copied=0`) |

The arena's own gates were not run, because the arena had no winning setting (see the arena report).

## Promotion recommendation

**Promote `DS4_LAZY_CAPACITY=1` on the current production image `ds4-flash-rs:tp2-peer-cache-fence-20261204` (= `latest`, `dc75087`, `sha256:e5e1c374…`). No image change is needed.**

Evidence:

| Workload | Lazy vs neighbouring controls |
|---|---|
| Coding fixture | +5.5 to +8.5% in 3/3 brackets |
| 25k C6 | +4.1 to +5.9% |
| 400k essay | +7 to +10% |
| Mixed 400k wave | +4 to +7% |

- Outputs: identical to a control everywhere.
- Prime time: unchanged.
- Memory: all memory gates pass.
- Accepted risk: the 25k-phase margin after 404k coding waves was 18–94 MiB in the flag experiment, which the pool's OOM retry absorbed without failure. If that margin later causes trouble, the fallback is `DS4_LAZY_CAPACITY=1 DS4_POOL_CLASSES=2`, with the same coding gain, half the 25k gain and 134–446 MiB margin.

Exact changes (not applied):

1. **`deploy/profiles/tp2-prefill.yml`** (this repo), after the `DS4_POOL_CLASSES` line:
   ```yaml
         # Skip capacity() (headroom check + pooled-transient reclaim) on layers whose experts are all resident.
         # 404k coding +5.5-8.5 %, 25k C6 +4-6 %, 400k essays +7-10 %, outputs identical; gates 2026-12-05.
         DS4_LAZY_CAPACITY: "${DS4_LAZY_CAPACITY:-1}"
   ```
2. **`~/llm/model-cli/templates/models/dsv41-flash-rust.yml`**, next to `DS4_POOL_CLASSES: "0"`:
   ```yaml
         DS4_LAZY_CAPACITY: "1"
   ```
   Then `cd ~/llm/model-cli && go run . sync` and restart the service with `model-cli switch dsv41-flash-rust`. The image line is unchanged.
3. **Harness:** add `DS4_LAZY_CAPACITY=1` to `benchmarks/harness/production.env`, remove `DS4_LAZY_CAPACITY` from `EXTRA` in `gen_override.py`, and regenerate `override.yml`. Future controls then include it.

## Fault attribution

No fault occurred in these eight boots. The one fault of the day, in the arena session's first control boot, is attributed in the [release-trace-core report](release-trace-core-20261205.md#catch-on-2026-12-05-0644-pst-sparse_mla_prefill_mg_kernel-read-window-indices-that-held-lse-floats):

- **Kernel:** `sparse_mla_prefill_mg_kernel<…, 32, …>` read LSE floats as window indices.
- **Cause:** a 64-head LSE stride on a 32-head workspace in `native/flash_mla.cu`.

It is a prompt-path bug present in `latest` as well. It is independent of this flag: the faulting boot had the flag off and ran a different image.

## Receipts

[`results/agents/lazy-gates-20261205/`](../results/agents/lazy-gates-20261205/):

- Runners: `gate-arm.sh`, `session.sh`, `runner.log`, `summary.log` (harness summary lines).
- Analysis: `gates_summary.py` → `gates-summary.jsonl`.
- Per arm: `.meta` (power limits, Xid before and after, OOM, fatal and request-error counts, core count), `.env` (container settings), `.vram`, `.metrics.jsonl`, `.server.log`, `.xid`, `.prefixls`, and `.out` / `.err`.
- Workload outputs: `N1-needles-400k.jsonl`; `M*-100k.jsonl` and `M*-400k.jsonl`; `EC1/EL/EC2/O1.jsonl`; `O1.sample`.
