# Handoff: stream lifetime and scratch-allocation experiments

## Current decision

Production `latest` and the model template were not changed. Do not promote the slot-fence/preflight candidates: the isolated v8 candidate's post-cold six-stream decode median was 116.7 tok/s versus 268.6 tok/s on exact `latest`; neither arm reproduced an OOM or Xid in that run. The original 1 GiB burst and virtual-read fault still need targeted reproducers. Start from item 1 in the repository's `TODO.md`.

## Durable artifacts

- `candidate-source-v8.patch` is the complete experimental source diff against base commit `dc750872efd65f54cf4f053e1300d87c3f47b125` (the exact `latest` source used for the candidate).
- `compose-v8-isolated.yml` and `compose-latest-isolated.yml` preserve the isolated-cache test configuration. They expect a valid `LITELLM_MASTER_KEY` from the ignored `/home/theo/llm/models/.env` and local model files at `/mnt/models/dsv41-flash-exl3`.
- All completed harness JSONL outputs are in this directory. Read [the report](../../../reports/minimal-slot-fence-vs-latest-20261204.md) for the outcomes and caveats.
- The candidate image remains local as `ds4-flash-rs:target-scratch-preflight-v8-20261204`, image ID `sha256:98cf31d3511d9fd6c31f34ebc121d1ee542abe68c64708f343daca183b427050`. Exact `latest` is `sha256:e5e1c374e5e1028bf7222c98e370997c4a727c4da9ae252c8ac49914e94d3f1e`.
- The build dependency is preserved at `/home/theo/.cache/flashinfer-946200de-handoff`, pinned to FlashInfer commit `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1`.

## Rebuild the candidate

Apply the patch to a worktree at the exact base commit; do not apply it directly to the current production workspace:

```bash
git worktree add /tmp/ds4-slot-fence-handoff dc750872efd65f54cf4f053e1300d87c3f47b125
git -C /tmp/ds4-slot-fence-handoff apply /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/minimal-slot-fence-vs-latest-20261204/candidate-source-v8.patch
cd /tmp/ds4-slot-fence-handoff
DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff cargo build --release --locked --features recipe-prefill,flashinfer-prefill
docker build -t ds4-flash-rs:target-scratch-preflight-v8-20261204 .
```

The tested checkout is still registered at `/tmp/ds4-min-slot-fence-20261204`; the patch and pinned build dependency above provide recovery if temporary files are cleaned. This repository has many unrelated linked experiment worktrees under `/tmp`; inspect them with `git worktree list --porcelain` before removing or pruning anything. The harness is the tracked `tools/six_streams.py`. Load the ignored model key into the environment before running it, as done in the saved session.

## Safety and test state

No inference test container from this work is running. The isolated prefix directories under `/tmp/ds4-prefix-v8-isolated` and `/tmp/ds4-prefix-latest-isolated` contain prior-run state; create fresh, separate empty directories for any cold comparison. Do not remove unrelated `/tmp/ds4-*` worktrees: other open experiments use them.
