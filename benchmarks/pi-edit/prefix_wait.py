"""Time coordinated Pi requests, including time spent waiting for the first client."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from urllib.request import Request, urlopen

from prefix_overlap import CASES, counters, load_body, metrics
from replay_gaps import stream


def payload(captures, case, wave, repeat):
    variant = {"warm": "shared", "cancel": "shared"}.get(wave, wave)
    body = json.loads(load_body(captures, case, variant))
    # Preserve the ordinary Pi system prompt in the first shared wave. Every
    # later group has a fresh namespace, identical for all arms of the trial.
    if repeat or wave == "cancel":
        group = "cancel" if wave == "cancel" else str(repeat)
        system = body["messages"][0]
        system["content"] = f"Benchmark cohort {group}.\n" + system["content"]
    body["max_tokens"] = 512
    return json.dumps(body).encode()


def cancel_during_prefill(base, key, body, started):
    req = Request(base + "/v1/chat/completions", data=body,
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = time.monotonic_ns()
    with urlopen(req, timeout=60) as response:
        deadline = time.monotonic() + 15
        while True:
            m = metrics(base, key)
            if m["requests_started"] == started + 1 and m["prefilling"] == m["logical_active"] == 1:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("failed to observe the single donor actively prefilling")
            time.sleep(.01)
        # Close the HTTP connection before consuming any model output. The
        # server's next observation of the disconnect can occur later.
        response.close()
    return dict(start_ns=start, done_ns=time.monotonic_ns(), cancelled=True,
                observed_prefilling=m["prefilling"], observed_processed_tokens=m["processed_tokens"])


def run_wave(base, key, captures, mode, wave, repeat, cases, donor):
    bodies = [payload(captures, case, wave, repeat) for case in cases]
    before = counters(base, key)
    release = Event()
    go = Barrier(len(cases) + 1)
    staged = (mode in ("wait", "wait-finish") and wave in ("shared", "partial")) or wave == "cancel"

    def client(i):
        go.wait(timeout=15)
        wait_reason = "immediate"
        if staged and i != donor:
            wait_reason = "released" if release.wait(30) else "timeout"
        if staged and i == donor:
            try:
                if wave == "cancel":
                    result = cancel_during_prefill(base, key, bodies[i], before["requests_started"])
                else:
                    result = stream(base, key, bodies[i], on_first=release.set if mode == "wait" else None)
            finally:
                release.set()
        else:
            result = stream(base, key, bodies[i])
        return result, wait_reason

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        jobs = [pool.submit(client, i) for i in range(len(cases))]
        arrival = time.monotonic_ns()
        go.wait(timeout=15)
        replies = [job.result() for job in jobs]
    after = counters(base, key)
    delta = {k: after[k] - before[k] for k in before}
    if delta["requests_started"] != len(cases):
        raise RuntimeError("native admission count differs from submitted clients")
    receipts = []
    for case, body, (r, reason) in zip(cases, bodies, replies):
        offset = (r["start_ns"] - arrival) / 1e6
        receipt = dict(case=case, request_sha256=hashlib.sha256(body).hexdigest(),
                       dispatch_ms=offset, dispatch_reason=reason, done_ms=(r["done_ns"] - arrival) / 1e6)
        if r.get("cancelled"):
            receipt.update({k: r[k] for k in ("cancelled", "observed_prefilling", "observed_processed_tokens")})
        else:
            receipt["first_ms"] = offset + r["first_ms"]
            receipt.update({k: r[k] for k in ("usage", "finish", "visible_sha256", "reasoning_sha256", "tools_sha256")})
        receipts.append(receipt)
    row = dict(mode=mode, wave=wave, repeat=repeat, donor=cases[donor], counters=delta,
               wave_ms=max(r["done_ms"] for r in receipts), streams=receipts)
    row["protocol_errors"] = protocol_errors(row)
    return row


def protocol_errors(row):
    wave, receipts = row["wave"], row["streams"]
    staged = (row["mode"] in ("wait", "wait-finish") and wave in ("shared", "partial")) or wave == "cancel"
    donor = next(i for i, r in enumerate(receipts) if r["case"] == row["donor"])
    restored = row["counters"]["prefix_reused_tokens"]
    leader = receipts[donor]
    release_ms = release_time(row, leader)
    checks = []
    for i, r in enumerate(receipts):
        if staged and i != donor:
            if r["dispatch_reason"] != "released" or r["dispatch_ms"] < release_ms:
                checks.append(f"{r['case']} dispatched outside the release rule")
        elif r["dispatch_reason"] != "immediate":
            checks.append(f"{r['case']} unexpectedly held")
    # These exact Pi fixtures share the 49,152 checkpoint. The partial
    # fixture primes 24,576 rows per client before the timed group arrives.
    expected = {"ordinary": 0, "distinct": 0, "prime": 0,
                "shared": 98304 if staged else 0, "partial": 122880 if staged else 73728}
    if wave == "warm":
        expected[wave] = sum((r["usage"]["prompt_tokens"] - 1) // 64 * 64 for r in receipts)
    if wave in expected and restored != expected[wave]:
        checks.append(f"expected {expected[wave]} restored tokens, got {restored}")
    return checks


def release_time(row, donor):
    return donor["done_ms"] if row["mode"] == "wait-finish" or row["wave"] == "cancel" else donor["first_ms"]


def inspect_tools(base, key, captures, shared_only=False):
    """Replay from a completed or shared-only tier and retain the first tool actions."""
    for wave, repeat in [("shared", i) for i in range(len(CASES))] + [("partial", 0)]:
        bodies = [payload(captures, case, wave, repeat) for case in CASES]
        before = counters(base, key)
        barrier = Barrier(len(CASES))
        with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
            jobs = [pool.submit(stream, base, key, body, barrier, capture_tools=True) for body in bodies]
            responses = [job.result() for job in jobs]
        after = counters(base, key)
        restored = after["prefix_reused_tokens"] - before["prefix_reused_tokens"]
        expected = len(CASES) * 49152 if shared_only else sum(
            (r["usage"]["prompt_tokens"] - 1) // 64 * 64 for r in responses)
        if after["requests_started"] - before["requests_started"] != len(CASES) or expected != restored:
            raise RuntimeError(f"inspection restore mismatch: expected {expected}, got {restored}")
        print(json.dumps(dict(wave=wave, repeat=repeat, restored=restored,
                  streams=[dict(case=c, request_sha256=hashlib.sha256(b).hexdigest(), **{
                      k: r[k] for k in ("usage", "finish", "visible_sha256", "reasoning_sha256", "tools_sha256", "tool_calls")
                  }) for c, b, r in zip(CASES, bodies, responses)])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("mode", choices=("immediate", "wait", "wait-finish", "inspect-tools", "inspect-shared-only"))
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--skip-cancel", action="store_true", help="run only the ten completion and restore waves")
    args = parser.parse_args()
    key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
    if args.mode.startswith("inspect-"):
        inspect_tools(args.base, key, args.captures, args.mode == "inspect-shared-only")
        raise SystemExit(0)
    def run(wave, repeat=0, cases=CASES, donor=0):
        print(json.dumps(run_wave(args.base, key, args.captures, args.mode, wave, repeat, cases, donor)), flush=True)
    run("ordinary")
    run("distinct")
    for i in range(len(CASES)):
        run("shared", i, donor=i)
        run("warm", i, donor=i)
    run("prime", cases=CASES[:1])
    run("partial")
    if not args.skip_cancel:
        run("cancel")
