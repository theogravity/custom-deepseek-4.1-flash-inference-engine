# Pi coding task

Pi reads a failing Go flag-parser test, edits the parser and reruns the tests. The grader checks the final tree in a fresh sandbox with an additional private-to-the-agent test. The prompts and grader in this directory were used for the published agentic coding comparison. The fixture intentionally starts with a failing test. [Task, controls and results](../reports/pi-coding.md)

The included provider file and extension reproduce the workstation's Pi configuration. The driver requires Pi release 1.4.0, a sandbox-compatible Node.js binary (tested with the official Linux x64 distribution of v22.23.3), Go, bubblewrap and socat on Linux. The engine serves on port 8001. Set `LITELLM_MASTER_KEY` in the calling shell. `PI_RELEASE_DIR` and `PI_NODE_BINARY` override the Pi release directory and Node executable. Run from a private temporary copy of this directory. The driver records the first failing-test request there for replay.

```sh
umask 077
run_dir=$(mktemp -d)
cp -R benchmarks/pi-edit/. "$run_dir"
cd "$run_dir"
mkdir cache
# Set PI_NODE_BINARY to the extracted bin/node if the host Node needs private libraries.
python3 setup.py
python3 -c 'import json,os,trial; print(json.dumps(trial.one(os.environ["LITELLM_MASTER_KEY"], 0), indent=2))'
```

## Tool-return gaps on round 43

Run `tool_gaps.py` in the same private temporary copy after the setup above. Point `SETUP_REPO` to an `llm-setup` checkout containing commit `d36fc683`. The additional tasks extract the self-update and model-variant packages from that revision. Each starts with a failing public test and has a separate held-out test. Use distinct instance IDs for independent sessions. Run one task at a time.

```sh
python3 tool_gaps.py --case flags --setup-repo "$SETUP_REPO" --instance flags-short > flags-short.json
python3 tool_gaps.py --case selfupdate --setup-repo "$SETUP_REPO" --with-reference --instance selfupdate-long > selfupdate-long.json
python3 tool_gaps.py --case variant --setup-repo "$SETUP_REPO" --with-reference --cold-build-cache --instance variant-long-cold > variant-long-cold.json
```

All three cases support both options. `--with-reference` attaches the pinned repository source and documentation to the first user message, making the long-history condition reproducible. `--cold-build-cache` gives Pi an empty Go build cache for its first command. Later commands reuse that cache. By default the agent starts with the Go cache prepared by `setup.py`.

The relay records receipt of the tool-result POST, first substantive response event, and the prior SSE `[DONE]` flush on one monotonic clock. It pairs the preceding assistant tool IDs with the submitted results, counting a parallel tool batch once. The interval includes tool execution, Pi dispatch and local transport. Subtracting the configured 200 ms grace period estimates time available to background work. Actual scheduler admission also depends on foreground traffic and RAM snapshot capacity. Round 43 counts EOS in completion usage, so committed history length is prompt plus completion tokens minus one.

The CLI emits the receipt on task or measurement failure. A successful exit requires the original tests and held-out test to pass, the inspect/test/edit/test workflow to complete, and at least one matched transition with a completed consumer and a first event. Use `all_pairs_complete` to distinguish sessions with partial timing coverage. The round 45 report gives the observed gaps and serving decision. [Round 45 results](../reports/idle-prefill-round45.md)

To keep a session for a paired replay, pass `--save-requests <new-directory>` to `tool_gaps.py` and retain its JSON receipt. The directory contains the benchmark conversation and tool results. On each fresh experimental server, the replay client verifies every request against that receipt before sending it. Run the same client command on each arm.

```sh
python3 replay_gaps.py --base "$BENCH_URL" --trial selfupdate-long-cold.json --requests "$CAPTURE_DIR"
```

The default replay submits the next frozen request after the interval observed in Pi. It compares streamed output against the assistant history Pi forwarded on the next turn, including reasoning, visible text and ordered tool arguments. It also checks usage and finish status. The final response has no subsequent assistant history and can be compared across arms. The program emits one JSON row per response. Inspect `source_differences` and `arrivals_within_50ms` before interpreting latency.

For the occupied-server experiment, `--probe-after-turn 4 --probe-after-turn 5 --probe-after-turn 7` schedules six one-token foreground requests 450 ms after each selected producer. It independently schedules the frozen consumer at 4,303 ms. Each row includes the actual probe arrival offsets and consumer gap. Use separate session prefixes for this experiment and the natural-gap replay.

## Concurrent cold prefixes

Round 46 uses the first saved request from each of the three round 45 long, cold-build trials. Set `CAPTURES` to the directory containing `flags-long-cold`, `selfupdate-long-cold` and `variant-long-cold`. Set `DSV41_API_KEY` or `API_KEY` for replay. Run the six waves in sequence on an exclusive server, first on the round 43 release, then on the observer build with `DS4_PREFIX_OVERLAP=1`. Give each boot its own empty prefix directory. Preserve the two receipts under separate filenames.

```sh
python3 prefix_overlap.py "$CAPTURES" > control.jsonl
# Run after starting the observer build.
python3 prefix_overlap.py "$CAPTURES" > observer.jsonl
python3 prefix_overlap.py --check-pair control.jsonl observer.jsonl
```

The paired check verifies the six fixtures, stream hashes, usage, finish reasons, restored rows and bounds on matching pending checkpoints. Same-reference requests start together in the cold wave. The warm repeat and the partial restore after a shorter prime exercise different admission states.

To measure complete agent sessions, use the private Pi copy and Go cache prepared above. Set `LITELLM_MASTER_KEY`. Give each cohort a fresh marker shared by its three tasks to allow reuse within the cohort. Each Pi process picks its own tools and next request time. The driver emits grading and stream status for each task and exits unsuccessfully if the results or native admission counters fail to reconcile.

```sh
python3 prefix_fanout.py "$SETUP_REPO" ordinary-run-1 > ordinary-live.json
python3 prefix_fanout.py "$SETUP_REPO" reference-run-1 --with-reference > reference-live.json
```
