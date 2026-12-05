# Slot-pool reuse dependencies vs `latest` (2026-12-04)

Report: `../../../reports/slot-pool-internal-deps-20261204.md`.

- `run-arms.sh`: the runner (`bash run-arms.sh latest:latest cand:cand-nodeps fence:fence-default`). It expects `compose-<arm>.yml` under `/tmp/ds4-pooldeps-<arm>-compose.yml`, an empty `/tmp/ds4-prefix-pooldeps-<arm>` directory per arm, and `LITELLM_MASTER_KEY` in `~/llm/models/.env`.
- `compose-latest.yml`, `compose-cand.yml`, `compose-fence.yml`: the isolated-cache compose files (production settings; `cand` adds `DS4_SLOT_POOL_INTERNAL_DEPS=0`).
- `<label>-cold400k.jsonl` / `<label>-decode.jsonl`: `tools/six_streams.py` output (seed 9061204; `--input 400000 --output 800 --rounds 2`, then `--output 256 --rounds 7`). `.err` files hold client stderr.
- `<label>.server.log`, `<label>.vram` (free MiB of GPUs 1 and 2 every 2 s from "serving" to the end of the arm).
- `fence-default-xid.txt`: the kernel Xid 31 record for the fence-control arm. `images.txt`: image IDs. `candidate-source.patch`: diff of the candidate against `0615863`.
- `summary.log`: per-arm round summaries and new-Xid counts.
