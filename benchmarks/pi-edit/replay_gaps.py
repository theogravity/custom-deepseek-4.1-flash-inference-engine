"""Replay a frozen Pi session with its observed tool gaps on an isolated server."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

from tool_gaps import measurement
from trial import digest


def stream(base, key, payload, barrier=None, on_first=None, capture_tools=False):
    req = Request(base + "/v1/chat/completions", data=payload,
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    if barrier is not None:
        barrier.wait(timeout=15)
    start = time.monotonic_ns()
    with urlopen(req, timeout=180) as response:
        return read_stream(response, start, on_first, capture_tools)


def native_events(response):
    """Yield complete SSE data events. Native keep-alive comments carry no data."""
    fields = []
    for line in response:
        if not line.endswith(b"\n"):
            raise ValueError("unterminated native SSE line")
        field = line[:-1].removesuffix(b"\r")
        if field.startswith(b":"):
            continue
        if field.startswith(b"data:"):
            fields.append(field[5:].removeprefix(b" "))
        elif field:
            raise ValueError("unexpected native SSE field")
        elif fields:
            yield b"\n".join(fields)
            fields.clear()
    if fields:
        raise ValueError("unterminated native SSE event")


def strict_object(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return parsed


def reject_constant(value):
    raise ValueError("non-finite JSON number")


def strict_json(data):
    return json.loads(data, object_pairs_hook=strict_object, parse_constant=reject_constant)


def check_native_chunk(packet, finish, usage):
    choices = packet.get("choices")
    if not isinstance(choices, list) or usage is not None:
        raise ValueError("unexpected native packet or packet after final usage")
    counts = packet.get("usage")
    if counts is not None:
        if choices or finish is None:
            raise ValueError("usage must follow the finish chunk")
        if any(type(counts.get(k)) is not int or counts[k] <= 0 for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError("invalid usage counts")
        if "total_tokens" in counts and (type(counts["total_tokens"]) is not int or
                counts["total_tokens"] != counts["prompt_tokens"] + counts["completion_tokens"]):
            raise ValueError("invalid usage total")
        return
    if finish is not None or len(choices) != 1:
        raise ValueError("unexpected choice count or delta after finish")
    choice = choices[0]
    if type(choice.get("index")) is not int or choice["index"] != 0 or not isinstance(choice.get("delta"), dict):
        raise ValueError("invalid native choice")
    if choice.get("finish_reason") not in (None, "stop", "length", "tool_calls"):
        raise ValueError("invalid finish reason")
    delta = choice["delta"]
    for field in ("content", "reasoning_content"):
        if delta.get(field) is not None and not isinstance(delta[field], str):
            raise ValueError("invalid native text")
    if delta.get("tool_calls") is not None and not isinstance(delta["tool_calls"], list):
        raise ValueError("invalid native tool calls")


def read_stream(response, start, on_first=None, capture_tools=False, *, strict=False, on_done=None):
    """Consume native single-choice SSE from either HTTP or a captured byte stream."""
    first = done = finish = usage = None
    text, reasoning, calls = [], [], {}
    events = native_events(response) if strict else (line[5:].strip() for line in response if line.startswith(b"data:"))
    parse = strict_json if strict else json.loads
    for data in events:
        if done is not None:
            raise ValueError("trailing native event after DONE")
        if data == b"[DONE]":
            done = on_done() if on_done is not None else time.monotonic_ns()
            if strict:
                continue  # Consume to the HTTP message boundary, including trailing frames.
            break
        packet = parse(data)
        if packet.get("error"):
            raise ValueError("replay stream error")
        if strict:
            check_native_chunk(packet, finish, usage)
        if packet.get("usage"):
            usage = {k: packet["usage"][k] for k in ("prompt_tokens", "completion_tokens")}
        for choice in packet.get("choices", []):
            d = choice.get("delta", {})
            if first is None and any(d.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                first = time.monotonic_ns()
                if on_first is not None:
                    on_first()
            text.append(d.get("content") or "")
            reasoning.append(d.get("reasoning_content") or "")
            for call in d.get("tool_calls") or []:
                if strict and (type(call["index"]) is not int or call["index"] < 0):
                    raise ValueError("invalid tool index")
                target = calls.setdefault(call["index"], [[], []])
                fn = call.get("function") or {}
                target[0].append(fn.get("name") or "")
                target[1].append(fn.get("arguments") or "")
            finish = choice.get("finish_reason") or finish
    if not (done is not None and usage and usage["completion_tokens"] > 0 and finish in ("stop", "tool_calls", "length")):
        raise ValueError("incomplete replay response")
    if first is None and not strict:
        raise ValueError("incomplete replay response")
    tools = [("".join(parts[0]), parse("".join(parts[1]))) for i, parts in sorted(calls.items())]
    if strict and (sorted(calls) != list(range(len(calls))) or
                   any(not name or not isinstance(args, dict) for name, args in tools)):
        raise ValueError("invalid tool call")
    if finish == "tool_calls" and not tools:
        raise ValueError("missing tool call in completed response")
    def hash_text(parts):
        return digest("".join(parts).encode())
    result = dict(start_ns=start, done_ns=done, first_ms=(first-start)/1e6 if first is not None else None,
                  wall_ms=(done-start)/1e6, usage=usage, finish=finish, visible_sha256=hash_text(text),
                  reasoning_sha256=hash_text(reasoning),
                  tools_sha256=digest(json.dumps(tools, sort_keys=True, allow_nan=not strict).encode()),
                  tool_names=[name for name, _ in tools])
    if capture_tools:
        result["tool_calls"] = tools
    return result


def probes(base, key, label, turn):
    barrier = Barrier(6)
    def one(i):
        body = dict(model="DeepSeek V4.1 Flash", messages=[dict(role="user",
                    content=f"{label} turn {turn}, client {i}. Reply with the digit 7.")],
                    temperature=0, reasoning_effort="none", max_tokens=1, stream=True, stream_options={"include_usage": True})
        return stream(base, key, json.dumps(body).encode(), barrier)
    with ThreadPoolExecutor(max_workers=6) as workers:
        return list(workers.map(one, range(6)))


def idle_tokens(base, key):
    req = Request(base + "/metrics", headers={"Authorization": "Bearer " + key})
    with urlopen(req, timeout=10) as response:
        return json.load(response)["idle_tool_prefill_tokens"]


def at(deadline_ns):
    time.sleep(max(0, (deadline_ns-time.monotonic_ns())/1e9))


def probe_at(base, key, label, turn, deadline_ns):
    at(deadline_ns - 25_000_000)
    counter = idle_tokens(base, key)
    at(deadline_ns)
    return counter, probes(base, key, label, turn)


def recorded_assistant(body):
    msg = next(m for m in reversed(body["messages"]) if m["role"] == "assistant")
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg.get("tool_calls", [])]
    return dict(visible_sha256=digest((msg.get("content") or "").encode()),
                reasoning_sha256=digest((msg.get("reasoning_content") or "").encode()),
                tools_sha256=digest(json.dumps(calls, sort_keys=True).encode()))


def replay(args, key):
    receipt = json.loads(args.trial.read_text())
    t = receipt["trial"]
    m = measurement(t)
    if not m["measurement_valid"] or not m["all_pairs_complete"]:
        raise ValueError("replay requires a fully timed, graded Pi task")
    gaps = {q["consumer"]: q["gap_ms"] for q in m["transitions"]}
    scheduled = set(args.probe_after_turn)
    if not scheduled <= {q["producer"] for q in m["transitions"]}:
        raise ValueError("foreground probe requires a recorded tool return")
    payloads, expected = [], []
    for r in t["turns"]:
        body = json.loads((args.requests / f"{r['turn']}.json").read_text())
        if digest(json.dumps(body, sort_keys=True).encode()) != r["request_sha256"]:
            raise ValueError("saved request differs from original trial")
        if payloads:
            expected.append(recorded_assistant(body))
        payloads.append(json.dumps(body).encode())
    expected.append({})  # Last answer is absent from the Pi request history.
    previous = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for r, payload, fields in zip(t["turns"], payloads, expected):
            turn = r["turn"]
            planned = gaps.get(turn)
            probe_job = None
            if previous is not None:
                if planned is None:
                    raise ValueError("missing inter-turn timing")
                if turn-1 in scheduled:
                    planned = args.occupied_gap_ms
                    probe_job = pool.submit(probe_at, args.base, key, t["instance"], turn-1,
                                            previous + round(args.probe_at_ms*1e6))
                deadline = previous + round(planned*1e6)
                at(deadline - 25_000_000)
            before = idle_tokens(args.base, key)
            if previous is not None:
                at(deadline)
            response = stream(args.base, key, payload)
            actual = (response["start_ns"]-previous)/1e6 if previous is not None else None
            probe_counter, extra = probe_job.result() if probe_job else (None, [])
            offsets = [(q["start_ns"] - previous)/1e6 for q in extra]
            timing_valid = ((actual is None or abs(actual-planned) <= 50)
                            and all(abs(x-args.probe_at_ms) <= 50 for x in offsets))
            fields = dict(fields, usage=r["usage"], finish=r["finish"])
            mismatches = [k for k,v in fields.items() if response[k] != v]
            print(json.dumps(dict(turn=turn, request_sha256=r["request_sha256"], planned_gap_ms=planned,
                                  actual_gap_ms=actual, expected=fields, source_differences=mismatches,
                                  idle_tokens_before=before, probe_idle_tokens_before=probe_counter,
                                  probe_actual_offsets_ms=offsets, arrivals_within_50ms=timing_valid,
                                  response=response, foreground_probes=extra)), flush=True)
            previous = response["done_ns"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--requests", required=True, type=Path)
    parser.add_argument("--probe-after-turn", type=int, action="append", default=[])
    parser.add_argument("--probe-at-ms", type=float, default=450)
    parser.add_argument("--occupied-gap-ms", type=float, default=4303)
    args = parser.parse_args()
    if args.probe_at_ms < 0 or args.probe_at_ms >= args.occupied_gap_ms:
        parser.error("probe arrival must fall within the controlled interval")
    replay(args, os.environ["LITELLM_MASTER_KEY"])
