# Benchmark scripts (as run from `/tmp/c46`)

Snapshots of the shell protocols behind the experiment ledger, copied verbatim on 2026-11-29.
They assume `/tmp/c46` as the working directory (outputs, `sel.log`, `repro.log`), the Compose
files of this repo, `~/llm/models/.env` for the API key, and the production container name
`dsv41-flash-rust` (stopped for the duration of a run, switched back with `model-cli switch`).
Run them with `env -u SHELLOPTS bash <script>` (see the SHELLOPTS note in the top-level AGENTS.md).

| Script | Protocol |
|---|---|
| `run.sh <label> <image> [ENV=VAL…]` | Fresh server; `edit_scaling.py` C4 then C6, 7 waves each (`CLIENTS="4 6"`). Summarize with `summ.py <label>-c4.jsonl <label>-c6.jsonl` |
| `cold.sh <label> <image> [ENV…]` | Fresh server, ~11k warm-up, cold 16k / 60k / 60k / 196k prompts with fresh seeds. `WARMSERVER=1` inserts two C6 waves before the cold prompts (the decode-hot production state) |
| `tailq.sh <label> <image> [ENV…]` | Agent-turn TTFT: fresh server, 11k warm-up, one C6 wave, then fresh 1k / 2k / 4k / 8k / 12.7k / 16k prompts, then two C6 waves (`c6post`). Appends one summary line to `sel.log` |
| `rep16.sh` | Reproducer for the round-16 race: warm-up, one C6 wave, 12.6k then 16.4k prompt; six arms with `DS4_TP2_SHARD_FROM_FULL` on/off |
| `repro196.sh <label> <runs> <image> [ENV…]` | Fresh-process 196k gate: one cold ~196k request per fresh server, counts new Xids (`repro.log`) |
| `prof-c6nvtx.sh`, `prof-tail.sh` | Nsight captures (`-t cuda,osrt,nvtx`) of a C6 wave / a 4k tail after decode; `nvtx.py <sqlite>` attributes GPU busy time per NVTX range, `util.py` summarizes kernels |
| `override.yml` | Compose override passing the experiment env vars through; **keep its defaults equal to the shipped Compose** (a stale 256 MiB `DS4_TRANSIENT_POOL_MIB` here made a day of absolute numbers pessimistic) |
| `nsys-nvtx.yml` | Compose override that wraps the entrypoint in `nsys launch` |
