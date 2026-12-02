# Native engine (round 19) vs the local vLLM recipe, same session (2026-11-29, GPU base state)

Same workstation, same EXL3 pack, same scripts, run back to back in one session: native round 19
(`ds4-flash-rs:tp2-round19-20261129`, static expert placement) first, then `model-cli switch
dsv41-flash-exl3` (the vLLM recipe: vLLM nightly + patch series, TP2, 512k context, CPU host
experts for decode, LMCache RAM/disk tiers, NVMe Engram), then back. Both GPUs at their base
state (600 W limit, 3090 MHz max; measured 2.78–2.84 GHz and 300–375 W under load — the earlier
reports ran with locked clocks and a 375 W limit), CPU socket cap raised from 180 W to the
platform maximum (225 W; the socket drew 110–125 W either way). Each arm ran the same order on a
warm server: code-edit decode at 1/4/6 clients, 28k-prefix agentic decode, agent-turn tails after
a six-client wave, prompts after decode, cold long prompts, a fresh TTFT probe, six concurrent
404k requests. No Xid on either side; every needle was found and every six-request pass returned
all prompts correct.

| Benchmark | Native round 19 | vLLM recipe |
|---|---:|---:|
| Code edit 25.6k, tok/s at 1 / 4 / 6 clients (6-wave medians) | 260 / 475 / 481 | 253 / 497 / 547 |
| Greedy agentic decode, 28k warm prefix, tok/s at 1 / 4 / 6 streams (pass 2) | 271 / 475 / 487 | 269 / 484 / 546 |
| Agent-turn TTFT after a 6-client wave, 1k / 2k / 4k / 8k / 12k / 16k new tokens (s) | 0.28 / 0.42 / 0.67 / 1.26 / 1.82 / 2.43 | 0.40 / 0.61 / 0.96 / 1.45 / 1.90 / 2.34 |
| Prompt after decode, 32k / 64k / 128k / 196k tokens, TTFT (s) | 4.59 / 8.87 / 17.31 / 25.81 | 3.72 / 6.61 / 12.01 / 16.53 |
| Cold prompt wall incl. answer, ~16k / 59k / 193k / 498k tokens (long_prefill.py) | 2.3 s (6684 tok/s) / 8.0 s (7421 tok/s) / 26.0 s (7432 tok/s) / 71.1 s (7010 tok/s) | 3.3 s (4693 tok/s) / 7.8 s (7544 tok/s) / 23.0 s (8395 tok/s) / 60.3 s (8263 tok/s) |
| Cold TTFT probe, 16k / 60k / 196k / 505k tokens (s) | 2.14 / 7.75 / 26.67 / 73.51 | 1.29 / 4.73 / 14.88 / 38.58 |
| Six concurrent ~404k requests (six400.py) | p1: 335 s / p2: 2 s | p1: 287 s / p2: 2 s |

Notes.

- The vLLM TTFT probe row (`cold_prefill.py --no-metrics`) ran on a second, idle vLLM boot right
  after start-up; its `long_prefill.py` row ran on the first boot after the decode benches. The
  native TTFT probe row ran on the warm production server after its decode benches.
- Six concurrent 404k requests: native finishes all six together at 334–335 s; vLLM finishes them
  one after another at 57 / 106 / 153 / 202 / 248 / 287 s (mean completion 176 s vs 334 s).
  Both restore the same prompts in ~2 s.
- Decode rates are aggregate tokens per second over the clients' generated tokens; they depend on
  the speculative drafter's acceptance, which depends on the text the model writes. The native
  engine's earlier 406 / 606 / 574 code-edit figures were measured with locked clocks and with
  prefixes already stored in the persistent prefix tier (see `experiment-ledger.md`, "The 600 gap
  explained"); the same-session control at this GPU state is appended below when complete.

Reading: at this state the two engines decode alike at one and four clients and vLLM leads by
~12 % at six; vLLM leads every prompt longer than ~8k tokens (fresh 196k 14.9 s vs 26.7 s, 505k
38.6 s vs 73.5 s, after decode 16.5 s vs 25.8 s at 196k); the native engine leads the short
agent-turn tails (1k–4k new tokens on a cached prefix, 0.28–0.67 s vs 0.40–0.96 s).

Scripts: `tools/edit_scaling.py`, `tools/cold_prefill.py`, `~/llm/patches/dsv41-bench/{decode_bench2,long_prefill,six400}.py`;
driver `/tmp/c46/vfull.sh`, table `/tmp/c46/vtable.py` (not kept; re-run with `benchmarks/harness/` drivers, `SERVER=external` for vLLM).
Raw files: `/tmp/c46/n19b-*`, `/tmp/c46/vllm-*`.

## Same-state control: round 18d vs round 19 against the persistent prefix tier (appended)

Same GPU state, `~/.cache/ds4-flash-rs/prefix` as in production, 7 waves, medians of waves 2–7:

| | C4 tok/s | C6 tok/s | reasoning / code bytes per C4 edit |
|---|---:|---:|---:|
| Round 18d (restores the stored prefixes) | 573 | 544 | 1,262 / 3,738 |
| Round 19 (own prefix namespace, computes them) | 493 | 512 | 2,044 / 3,036 |
| Round 18d with an empty tier (`dab18d`, earlier GPU state) | 484 | 475 | 2,044 / 3,036-class outputs |
| vLLM recipe | 497 | 547 | 1,737 / 3,280 |

The stored entries (written by older builds) make the model answer these edits with less reasoning
and more code, which the drafter accepts far more often: that is the whole 573-vs-493 gap. When
both engines compute the prefixes themselves, 18d is at 484 / 475 and round 19 at 503 / 545
(earlier GPU state). Removing the clock lock cost 18d about 5 % (601 → 573 on the stored prefixes).
