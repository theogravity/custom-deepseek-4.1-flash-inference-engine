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

### Timing the wait for a shared cold prefix

Use three fresh, exclusive round 43 boots with the same settings and a separate empty prefix directory per boot. Set `CAPTURES` and the replay API key as above. Run these commands in order, switching boots between the first three.

```sh
python3 prefix_wait.py "$CAPTURES" immediate > before.jsonl
python3 prefix_wait.py "$CAPTURES" wait > wait.jsonl
python3 prefix_wait.py "$CAPTURES" immediate > after.jsonl
python3 compare_prefix_wait.py before.jsonl wait.jsonl after.jsonl
```

Each boot repeats the cold shared-reference burst three times with fresh prefixes and rotates the leader. In the wait arm two clients hold their requests until the leader streams its first substantive output. The program measures all latencies from a common arrival time, including that wait. Each burst is then repeated warm. The driver also exercises independent requests, partial restoration and disconnecting a leader during prefill. The cancellation wave in all arms holds followers until the connection closes. A 30-second fallback releases waiting clients if the leader stalls. Any timed fallback marks the wave invalid for measuring the intervention.

The workload sets a 512-token output limit. The comparison checks payload identity, expected restored rows, dispatch and completion times, finish reason, usage and hashes of visible text, reasoning and canonical tool calls against both controls. It allows up to 50 ms after the common arrival or release event for local thread dispatch. It prints the full comparison and exits nonzero on a protocol error or output difference. This client coordinates known fixtures. The unchanged paths for independent and warm inputs provide controls for run-to-run variation.

For the completion-release variant, use another three empty boots. The follow-up uses `--skip-cancel` on all three runs and on the comparator. Run the middle boot with `python3 prefix_wait.py "$CAPTURES" wait-finish --skip-cancel` and compare with `python3 compare_prefix_wait.py --mode wait-finish --skip-cancel before.jsonl finish.jsonl after.jsonl`. This holds the followers through the leader’s SSE completion, including its decode time.

For action inspection, start the same release with a copy of a measured arm’s completed prefix tier. Run `python3 prefix_wait.py "$CAPTURES" inspect-tools` in a private directory and redirect stdout to a private JSONL file. This captures the proposed tool names and arguments without executing them. Compare request and output hashes to that arm before attributing any difference. To isolate the shared checkpoint, seed a fresh tier with only the control files for position 49,152, including both target and drafter payloads. Run `inspect-shared-only` with that tier. All three requests then arrive together without a separate leader and must each restore exactly 49,152 rows. The file payload’s first eight bytes identify its type, and the following eight little-endian bytes give the row count. The outer cache header occupies the first 72 bytes of each file. [Snapshot comparison tool](../harness/analysis/prefix_snapshot_diff.py)

### Native scheduler prefix-wait bracket (round 49)

Use three fresh isolated prefix tiers and the same candidate image, fixtures and model settings. Set `DS4_PREFIX_OVERLAP=1` on all three servers and `DS4_PREFIX_WAIT_MS=0`, `10000`, then `0`. The client reads `DSV41_API_KEY` or `API_KEY`. Run from this directory against the corresponding boot.

```sh
python3 native_prefix_wait.py "$CAPTURES" off --base "$BASE" > before.jsonl
python3 native_prefix_wait.py "$CAPTURES" on  --base "$BASE" > on.jsonl
python3 native_prefix_wait.py "$CAPTURES" off --base "$BASE" > after.jsonl
python3 native_prefix_wait.py --compare before.jsonl on.jsonl after.jsonl > comparison.json
```

The ten timing waves send their cohort together over HTTP, use the captured 64,000-token budget and four tools, and leave donor selection to the server. Three additional waves establish a long, tool-free prose donor, an unrelated active decoder, and cancellation of an identifiable donor with two followers. The first two require at least 8,192 pending draft-compatible rows alongside zero holds and zero restores. The cancellation arm observes both followers held before the disconnect and checks both were released. At most four clients run at once. Each JSONL row includes wire hashes, output and usage receipts, timing from the group release, native wait counters and actual accumulated hold time. The comparison reports unstable controls separately from candidate output drift and exits unsuccessfully on invalid protocol, unequal outputs, or missing completed shared and partial reuse.

### Replay a recorded native pressure window

Set `DS4_PI_PRESSURE_CAPTURE_DIR` to a **new directory path** when running the Pi trial or `prefix_fanout.py`. Its parent must exist. The forwarding process creates a mode-0700 directory and records the exact outgoing POST body, response bytes, pre-send timestamp and completion marker in private per-turn directories. It omits the authorization header. The same process can run distinct cases and phases into one fixture on one server boot. A second process needs a fresh directory. Use one fixture per independent source boot and keep the original live Pi grading and system receipts alongside it.

Run the following from this directory. Repeat the replay command on each fresh, isolated arm with its own arm label and receipt file. The replay key is read from `API_KEY`.

```sh
python3 replay_pressure.py "$FIXTURE" --inspect > source.jsonl
python3 replay_pressure.py "$FIXTURE" --arm before --base http://127.0.0.1:8001 > before.jsonl
```

`--inspect` works offline. Each row gives the phase, case, turn, body length and SHA-256, source timing, and completion status. A completion requires both a valid marker and a complete native SSE stream with usage, finish reason and `[DONE]`. An interrupted original contributes its exact request with `source_complete=false` and `original=null`. Count the two populations with `jq -s 'group_by(.source_complete) | map({source_complete: .[0].source_complete, count: length})' source.jsonl`.

Replay preloads and verifies the entire sequence, including any earlier warm-up cohort in that fixture. The local replay clock starts just before the scheduler thread launches. The earliest source request has planned offset zero, so its reported lag includes local scheduler startup. Sources with `send.ns` use its pre-send sample throughout. Older captures use `meta.json.dispatch_ns` throughout. Both clocks precede the network send. Capture bookkeeping, host scheduling, socket setup and server processing can all affect the interval between a sample and native admission.

The client flushes a `dispatch` row at each local pre-send sample and a `completion` row as each response finishes. The client records the local end of each active interval as `end_ns` under the dispatch lock. For a valid stream this is the fully framed `[DONE]` event. `completed_ns` follows response validation. An immediate EOS has no first content event and yields `first_ms=null`. Join the events by `fixture_sha256`, `arm` and `seq`. `planned_offset_ns`, `start_ns`, `replay_origin_ns` and signed `lag_ns` expose dispatch drift. `active_at_send` counts locally outstanding requests including the new send. `previous_seq`, `previous_started` and `previous_outstanding` show whether a prior turn in the same phase and case overlapped. A later frozen request may include tool results while its previous replay response is still running. A live Pi session waits for its own streaming response and subsequent tool execution. The replay sends the recorded histories on schedule and never executes proposed tools.

A valid completion reports token counts, finish reason, visible and reasoning hashes, an ordered tool-name hash and a hash of the ordered names and parsed, key-sorted arguments. Generated call IDs do not participate. `source_differences` identifies changed fields. Outcomes are `match`, `different`, `uncompared` (original interrupted), `http_error`, `transport_error` and `protocol_error`. Output differences allow the full schedule to run. HTTP, transport or protocol failures set a nonzero exit status after the other requests finish. `--timeout` controls the socket timeout in seconds (default 180). Ctrl-C or a guard termination closes the standalone client and its in-flight sockets immediately. If replay is interrupted, a dispatch without a completion identifies an outstanding or interrupted replay request. Keep these JSONL receipts together with native metrics, safety samples and the unfrozen live comparison for that arm.

### Optional timing of forwarded answer text

Pass `relay_timing=RelayTiming(on_visible=signal, keep_event_times=True)` on an
`EditCase` to instrument the ordinary Pi request path. The relay clocks complete
SSE events immediately after it flushes their delimiter to Pi's socket. Each
turn gains a `relay` receipt with the event count, first/last latency from
receipt of the Pi POST, and largest interval between successive events for
reasoning, visible text and streamed tool updates. An event counts once in each
channel it contains, including across choices. Tool updates cover IDs, names
and argument fragments. They measure stream delivery. Completion token usage
is a separate server quantity. Latency and gap fields are null when unobserved.

The optional `signal(turn, count, monotonic_ns)` receives only nonempty visible
events after flush. Use it to wake already prepared workers. Keep any blocking
work off the relay thread. The fine-grained timestamp array is opt-in and
contains no content. Persist the raw stream privately with
`DS4_PI_PRESSURE_CAPTURE_DIR` when independent replay is needed. Check
`relay.complete` before using full-turn measures. The receipt starts partial
and becomes complete after a terminated, flushed stream with finish and usage
reaches EOF.
