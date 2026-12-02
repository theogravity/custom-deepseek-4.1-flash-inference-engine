# Native engine vs the local vLLM recipe (2026-11-29)

Same workstation (two RTX PRO 6000 Blackwell at 375 W, 246 GB RAM), same EXL3 pack, same
benchmark scripts. The vLLM column is the local `dsv41-flash-exl3` recipe as measured on
2026-11-09 (see `~/llm/AGENTS.md`: vLLM nightly + patch series, TP2, 512k context, CPU host
experts for decode, LMCache RAM/disk tiers, NVMe Engram). The native column is one continuous
run of `ds4-flash-rs:c46-free2` (round 17 plus deferred event-ordered frees, the round-18b
candidate) on a server that had just served the code-edit and decode benches, i.e. the
decode-hot production state; VRAM stayed at 93.2 GiB per GPU throughout, no faults.

| Benchmark | vLLM recipe | Native engine | Native / vLLM |
|---|---:|---:|---:|
| Code edit, 25.6k-token module, aggregate tok/s at 1 / 4 / 6 clients (`tools/edit_scaling.py`, 6-wave medians; vLLM: published recipe numbers) | 282 / 518 / 557 | **406 / 606 / 574** | 1.44 / 1.17 / 1.03 |
| Greedy agentic decode on a 28k warm prefix, aggregate tok/s at 1 / 4 / 6 streams (`decode_bench2.py`, pass 2) | 250 / 450 / 535 | **404 / 604 / 574** | 1.62 / 1.34 / 1.07 |
| Cold prompt, time to the needle answer, ~16k / 60k / 196k / 505k tokens (`long_prefill.py`, wall clock incl. the short answer) | 3.0 / 6.8 / 18.6 / 44.7 s (TTFT) | 4.0 / 17.8 / 32.0 / 74.8 s | 0.75 / 0.38 / 0.58 / 0.60 |
| Same sizes, native TTFT probe right after (`tools/cold_prefill.py --timing-only`) | — | 4.7 / 12.4 / 29.1 / 77.3 s | — |
| Same sizes on a fresh native process earlier in the day (best of the day's controls, 16k / 60k / 196k) | — | 2.4–2.9 / 7.4–8.3 / 23.4–24.2 s | 0.8–1.2 / 0.8–0.9 / 0.77–0.80 |
| Six concurrent ~404k-token requests, cold (`six400.py`, pass 1 wall) | 265 s | 345 s | 0.77 |
| Same six requests repeated (prefix cache / LMCache restore) | 1–4 s | 2 s | — |
| Agent turn after a six-client wave: TTFT for 1k / 2k / 4k / 8k / 16k new tokens on a cached prefix (`benchmarks/harness/agent_tail.sh`) | not measured | 0.55 / 0.57 / 1.0 / 2.1 / 3.55 s | — |

Reading: the native engine leads on everything decode-bound (1.0–1.6x) and trails on long cold
prompts (0.4–0.8x), where vLLM's prefill path (CUDA-graph-free chunked prefill with its own
kernels, CPU host experts off for prefill) processes ~10k tok/s cold at 196k against our
~6k tok/s warm-server / ~8.3k fresh. The warm-server penalty on the native side is the shard
re-staging after decode (see rounds 9–15); fresh-process runs are 20–30% faster at 60–196k.

All native needles were found; the six-request pass returned all prompts correct. Scripts:
`~/llm/patches/dsv41-bench/{decode_bench2,long_prefill,six400}.py`, `tools/edit_scaling.py`,
`tools/cold_prefill.py`.
