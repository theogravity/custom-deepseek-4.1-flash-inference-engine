"""Replay three Pi admissions together against a fresh, private prefix tier."""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.request import Request, urlopen

from replay_gaps import stream


CASES = ("flags-long-cold", "selfupdate-long-cold", "variant-long-cold")


def load_body(captures, case, variant):
    folder = captures / case
    body = json.loads((folder / "requests/1.json").read_bytes())
    trial = json.loads((folder / "trial.json").read_bytes())
    request_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    if request_hash != trial["trial"]["turns"][0]["request_sha256"]:
        raise ValueError(f"first request differs from the recorded trial for {case}")
    if [m["role"] for m in body["messages"]] != ["system", "user"]:
        raise ValueError("expected a first-turn Pi capture")
    system, user = body["messages"]
    marker, newline, original = system["content"].partition("\n")
    if not newline or not re.fullmatch(r"Session [0-9a-f]{16}", marker):
        raise ValueError("missing Pi trial's session marker")
    if variant != "distinct":
        system["content"] = original
    block, = user["content"]
    text = block["text"].encode()
    n = trial["reference_bytes"]
    if hashlib.sha256(text[:n]).hexdigest() != trial["reference_sha256"]:
        raise ValueError("repository reference differs from the recorded trial")
    if variant == "ordinary":
        block["text"] = text[n:].decode()
    if variant in ("partial", "prime"):
        system["content"] = "Partial-restore benchmark.\n" + original
    if variant == "prime":
        # The 90 kB prefix reaches the 24,576 checkpoint and stops short of 49,152.
        block["text"] = text[:90000].decode(errors="ignore")
    body["max_tokens"] = 8
    return json.dumps(body).encode()


def metrics(base, key):
    req = Request(base + "/metrics", headers={"Authorization": "Bearer " + key})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def counters(base, key):
    m = metrics(base, key)
    return {k: m[k] for k in ("requests_started", "prefix_reused_tokens")} | m.get("prefix_overlap", {})


def run_wave(base, key, captures, variant, cases):
    payloads = [load_body(captures, case, variant) for case in cases]
    before = counters(base, key)
    barrier = Barrier(len(cases))
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        futures = [pool.submit(stream, base, key, body, barrier) for body in payloads]
        streams = [f.result() for f in futures]
    after = counters(base, key)
    delta = {k: after[k] - before[k] for k in before}
    if delta["requests_started"] != len(cases):
        raise RuntimeError("expected an isolated server with one admission per request")
    input_rows = sum(s["usage"]["prompt_tokens"] for s in streams)
    if "unrestored_rows" in delta and (delta["requests"] != len(cases) or
                                       delta["unrestored_rows"] != input_rows - delta["prefix_reused_tokens"]):
        raise RuntimeError("inconsistent admission counts")
    starts = [s["start_ns"] for s in streams]
    return dict(cases=cases, input_rows=input_rows, counters=delta,
                launch_spread_ms=(max(starts) - min(starts)) / 1e6,
                streams=[{k: s[k] for k in ("usage", "finish", "first_ms", "wall_ms", "visible_sha256",
                                             "reasoning_sha256", "tools_sha256")} for s in streams])


def check_pair(control_path, probe_path):
    def read(path):
        waves = [json.loads(line) for line in path.read_text().splitlines()]
        expected = ["ordinary", "distinct", "shared", "warm", "prime", "partial"]
        if [w["wave"] for w in waves] != expected:
            raise ValueError(f"incomplete wave sequence in {path}")
        return waves

    checked = []
    for baseline, observed in zip(read(control_path), read(probe_path)):
        name = observed["wave"]
        before, after = baseline["counters"], observed["counters"]
        if "target_rows" in before or "target_rows" not in after:
            raise ValueError(f"{name}: wrong observation mode")
        cases = CASES[:1] if name == "prime" else CASES
        count = len(cases)
        for wave in (baseline, observed):
            streams = wave["streams"]
            if tuple(wave["cases"]) != cases or len(streams) != count:
                raise ValueError(f"{name}: case mismatch")
            inputs = sum(s["usage"]["prompt_tokens"] for s in streams)
            if inputs != wave["input_rows"] or wave["counters"]["requests_started"] != count:
                raise ValueError(f"{name}: inconsistent inputs or admissions")
            for stream in streams:
                if (stream["finish"] not in ("stop", "tool_calls", "length") or
                        min(stream["usage"].values()) <= 0 or
                        any(not re.fullmatch(r"[0-9a-f]{64}", stream[k]) for k in
                            ("visible_sha256", "reasoning_sha256", "tools_sha256"))):
                    raise ValueError(f"{name}: incomplete response")
        restored = after["prefix_reused_tokens"]
        if restored != before["prefix_reused_tokens"] or after["requests"] != count:
            raise ValueError(f"{name}: different restore or admission counts")
        if not 0 <= restored <= inputs or after["unrestored_rows"] != inputs - restored:
            raise ValueError(f"{name}: inconsistent restored rows")
        for old, new in zip(baseline["streams"], observed["streams"]):
            for field in ("usage", "finish", "visible_sha256", "reasoning_sha256", "tools_sha256"):
                if old[field] != new[field]:
                    raise ValueError(f"{name}: output or usage differs for {field}")
        target, mode = after["target_rows"], after["draft_mode_rows"]
        matches, mode_matches = after["target_matches"], after["draft_mode_matches"]
        if not (0 <= mode <= target <= after["unrestored_rows"] and
                0 <= mode_matches <= matches < count and
                bool(target) == bool(matches) and bool(mode) == bool(mode_matches)):
            raise ValueError(f"{name}: invalid pending match totals")
        if name in ("shared", "partial") and (target <= 0 or target != mode):
            raise ValueError(f"{name}: did not establish shared pending draft-mode rows")
        # These captures share at most the 49,152 checkpoint; the private
        # partial-wave prime restores 24,576 rows separately for each entrant.
        if name in ("shared", "partial"):
            per_request = 24576 if name == "partial" else 0
            if restored != count * per_request or target > matches * (49152 - per_request):
                raise ValueError(f"{name}: pending rows exceed the cold shared checkpoints")
        if name in ("distinct", "warm", "prime") and (target or mode):
            raise ValueError(f"{name}: unexpected pending match")
        if name in ("partial", "warm") and after["prefix_reused_tokens"] <= 0:
            raise ValueError(f"{name}: expected restored rows")
        checked.append(name)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("captures", type=Path, nargs="?")
    group.add_argument("--check-pair", nargs=2, type=Path, metavar=("CONTROL", "PROBE"))
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    if args.check_pair:
        print(json.dumps(check_pair(*args.check_pair)))
        raise SystemExit(0)
    key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
    for name, variant, cases in [
        ("ordinary", "ordinary", CASES), ("distinct", "distinct", CASES),
        ("shared", "shared", CASES), ("warm", "shared", CASES),
        ("prime", "prime", CASES[:1]), ("partial", "partial", CASES),
    ]:
        print(json.dumps({"wave": name, **run_wave(args.base, key, args.captures, variant, cases)}), flush=True)
