"""Run simultaneous Pi arrivals on an isolated native prefix-wait off/on/off bracket."""
import argparse
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Barrier, Event
from urllib.request import Request, urlopen

from compare_prefix_wait import FIELDS, MAX_DISPATCH_LAG_MS, WAVES
from prefix_overlap import CASES, metrics
from prefix_wait import payload
from replay_gaps import stream


STRESS = ("long-prose", "active-decoder", "cancel-donor")
PROTOCOL = WAVES[:-1] + [(name, 0) for name in STRESS]
COUNTERS = ("deferred", "completed", "interrupted", "timed_out", "bypassed", "cancelled", "matched_rows", "wait_us")
PROSE = ("Write numbered paragraphs from 1 to 150 explaining one different aspect of Go testing "
         "in each paragraph. Include at least two sentences per paragraph, keep going in order, "
         "and do not summarize or call a tool.")


def cases_for(wave):
    if wave == "prime":
        return CASES[:1]
    if wave == "long-prose":
        # A second short follower could legitimately donate to a third client.
        return CASES[:2]
    if wave == "active-decoder":
        return ("unrelated-decoder", *CASES)
    return CASES


def request_body(captures, case, wave, repeat):
    if case == "unrelated-decoder":
        model = json.loads((captures / CASES[0] / "requests/1.json").read_bytes())["model"]
        body = dict(model=model, messages=[dict(role="user", content=PROSE)], stream=True,
                    stream_options={"include_usage": True}, max_tokens=4096, temperature=0)
    else:
        original = json.loads((captures / case / "requests/1.json").read_bytes())
        variant = "shared" if wave in STRESS else wave
        body = json.loads(payload(captures, case, variant, repeat))
        body["max_tokens"] = original["max_tokens"]
        if wave in STRESS:
            body["messages"][0]["content"] = "Native prefix stress " + wave + ".\n" + body["messages"][0]["content"]
        if wave == "long-prose":
            # Tools affect the rendered prefix. Remove them for the followers
            # as well, and preserve the captured shared repository reference.
            body.pop("tools", None)
            body["max_tokens"] = 1024 if case == CASES[0] else 32
            block, = body["messages"][1]["content"]
            reference_bytes = json.loads((captures / case / "trial.json").read_bytes())["reference_bytes"]
            reference = block["text"].encode()[:reference_bytes].decode()
            suffix = PROSE if case == CASES[0] else f"Reply with just the word ready for {case}."
            block["text"] = reference + "\n\n" + suffix
    return json.dumps(body).encode()


def observe(base, key, predicate, description, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        m = metrics(base, key)
        if predicate(m):
            return m
        if time.monotonic() >= deadline:
            raise RuntimeError("did not observe " + description)
        time.sleep(.025)


def snapshot(m, arm):
    wait = m.get("prefix_wait")
    if (arm == "on") != bool(wait and wait["max_ms"] > 0):
        raise ValueError("live scheduler wait setting differs from requested arm")
    if not isinstance(m.get("prefix_overlap"), dict):
        raise ValueError("native comparison requires DS4_PREFIX_OVERLAP=1 on all boots")
    return dict(requests_started=m["requests_started"], prefix_reused_tokens=m["prefix_reused_tokens"],
                observed_overlap_rows=m["prefix_overlap"]["draft_mode_rows"],
                **{k: wait[k] if wait else 0 for k in COUNTERS})


def idle(base, key):
    return observe(base, key, lambda m: m["logical_active"] == 0 and not (m.get("prefix_wait") or {}).get("waiting", 0),
                   "an idle server")


def result_receipt(case, body, result, start):
    req = json.loads(body)
    row = dict(case=case, request_sha256=hashlib.sha256(body).hexdigest(),
               max_tokens=req["max_tokens"], tools=len(req.get("tools", [])),
               dispatch_ms=(result["start_ns"] - start) / 1e6, done_ms=(result["done_ns"] - start) / 1e6)
    if result.get("cancelled"):
        row["cancelled"] = True
    else:
        row["first_ms"] = row["dispatch_ms"] + result["first_ms"]
        row.update({k: result[k] for k in FIELDS})
    return row


def run_wave(base, key, captures, arm, wave, repeat):
    cases = cases_for(wave)
    bodies = [request_body(captures, case, wave, repeat) for case in cases]
    initial = idle(base, key)
    before = snapshot(initial, arm)
    max_ms = (initial.get("prefix_wait") or {}).get("max_ms", 0)
    evidence = {}
    gate = Event()

    def cancel_leader():
        req = Request(base + "/v1/chat/completions", data=bodies[0], headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json"})
        sent = time.monotonic_ns()
        with urlopen(req, timeout=180):
            if not gate.wait(90):
                raise TimeoutError("donor cancellation was never signalled")
        return dict(start_ns=sent, done_ns=time.monotonic_ns(), cancelled=True)

    def open_group(indices):
        barrier = Barrier(len(indices) + 1)
        jobs = [pool.submit(stream, base, key, bodies[i], barrier) for i in indices]
        release = time.monotonic_ns()
        barrier.wait(timeout=15)
        return jobs, (release - start) / 1e6

    def sample(m):
        return dict(elapsed_ms=(time.monotonic_ns() - start) / 1e6,
                    started=m["requests_started"] - before["requests_started"], resident=m["resident"], decoding=m["decoding"],
                    prefilling=m["prefilling"], waiting=(m.get("prefix_wait") or {}).get("waiting", 0))

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        start = time.monotonic_ns()
        if wave not in STRESS:
            jobs, release = open_group(range(len(cases)))
        else:
            # Edge cases establish one specific predecessor. All measured
            # followers still enter over HTTP together, immediately upon the gate.
            leader = pool.submit(cancel_leader) if wave == "cancel-donor" else pool.submit(stream, base, key, bodies[0])
            try:
                state = "decoding" if wave == "active-decoder" else "prefilling"
                def predecessor(m):
                    if leader.done():
                        raise RuntimeError("predecessor finished before follower launch")
                    return m["requests_started"] == before["requests_started"] + 1 and m["resident"] == m[state] == 1
                evidence["predecessor"] = sample(observe(base, key, predecessor, state + " predecessor"))
                followers, release = open_group(range(1, len(cases)))
                if wave == "cancel-donor":
                    def cancellable(m):
                        if arm == "on":
                            return (m["requests_started"] == before["requests_started"] + 1 and
                                    m["resident"] == m["prefilling"] == 1 and
                                    (m.get("prefix_wait") or {}).get("waiting") == len(followers))
                        return m["resident"] == m["prefilling"] == len(cases)
                    evidence["at_cancel"] = sample(observe(base, key, cancellable, "donor with followers"))
                else:
                    def overlapping(m):
                        if leader.done():
                            raise RuntimeError("predecessor finished before overlap was observed")
                        return (m["resident"] == len(cases) and m["prefilling"] >= 1 and
                                (wave == "long-prose" or m["decoding"] >= 1))
                    evidence["overlap"] = sample(observe(base, key, overlapping, "predecessor and all followers resident"))
            finally:
                gate.set()
            jobs = [leader, *followers]
        streams = [result_receipt(case, body, job.result(), start) for case, body, job in zip(cases, bodies, jobs)]
    end = snapshot(idle(base, key), arm)
    return dict(arm=arm, wave=wave, repeat=repeat, max_wait_ms=max_ms, cohort_release_ms=release,
                evidence=evidence, counters={k: end[k] - v for k, v in before.items()}, streams=streams,
                wave_ms=max(r["done_ms"] for r in streams))


def validate(row, arm):
    """Check the wire receipts and native counters independently of the other boots."""
    wave, streams, c = row["wave"], row["streams"], row["counters"]
    issues = []

    def check(ok, message):
        if not ok:
            issues.append(message)

    check(arm == row["arm"] and ((0 < row["max_wait_ms"] <= 10000) if arm == "on"
                                   else row["max_wait_ms"] == 0), "wrong scheduler arm")
    check([r["case"] for r in streams] == list(cases_for(wave)), "wrong clients")
    check(c["requests_started"] == len(streams), "admission count differs from submitted clients")
    for name in ("requests_started", "prefix_reused_tokens", "observed_overlap_rows", *COUNTERS):
        check(type(c[name]) is int and c[name] >= 0, f"invalid counter {name}")
    check(c["deferred"] == sum(c[n] for n in ("completed", "interrupted", "timed_out", "cancelled")),
          "wait departures do not balance holds")
    check(bool(c["wait_us"]) == bool(c["deferred"]) == bool(c["matched_rows"]), "missing wait duration or matching rows")
    if arm == "off":
        check(all(c[k] == 0 for k in COUNTERS), "disabled policy reported wait activity")
    else:
        check(c["bypassed"] + c["deferred"] == len(streams), "not every entrant received an admission decision")
        check(c["matched_rows"] >= 8192 * c["deferred"], "hold had too little shared work")
    release = row["cohort_release_ms"]
    check(math.isfinite(release) and release >= 0, "invalid cohort release time")
    for i, r in enumerate(streams):
        check(bool(re.fullmatch("[0-9a-f]{64}", r["request_sha256"])), "missing request identity")
        check(0 <= r["dispatch_ms"] <= r["done_ms"] and math.isfinite(r["done_ms"]), "invalid stream timing")
        if wave not in STRESS or i > 0:
            check(0 <= r["dispatch_ms"] - release <= MAX_DISPATCH_LAG_MS, "client missed simultaneous dispatch")
        if wave == "cancel-donor" and i == 0:
            check(r.get("cancelled") is True and "first_ms" not in r, "donor cancellation not observed")
        else:
            check(not r.get("cancelled") and r["dispatch_ms"] <= r["first_ms"] <= r["done_ms"], "invalid first output")
            check(r["finish"] in ("stop", "length", "tool_calls") and
                  all(type(r["usage"].get(k)) is int and r["usage"][k] > 0 for k in ("prompt_tokens", "completion_tokens"))
                  and all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in FIELDS[2:]), "incomplete output receipt")
        if wave not in STRESS:
            check(r["max_tokens"] == 64000 and r["tools"] == 4, "real Pi options changed")
        if r["tools"] and not r.get("cancelled"):
            check(r["finish"] == "tool_calls", "Pi fixture did not issue a tool call")
    check(row["wave_ms"] == max(r["done_ms"] for r in streams), "incomplete wave time")
    restored = c["prefix_reused_tokens"]
    if wave == "warm":
        expected = sum((r["usage"]["prompt_tokens"] - 1) // 64 * 64 for r in streams)
        check(restored == expected, "warm restore differs from the full per-client prefix")
    if wave in ("ordinary", "distinct", "prime", "long-prose", "active-decoder"):
        check(restored == 0, "unexpected restore in cold control")
    if wave in ("ordinary", "distinct", "prime", "warm", "long-prose", "active-decoder"):
        check(c["deferred"] == 0, "unexpected scheduler hold")
    if wave in ("shared", "partial"):
        base = 73728 if wave == "partial" else 0
        increment = 24576 if wave == "partial" else 49152
        # A native timeout or bypass must remain visible as its own outcome.
        possible = {base + n * increment for n in range(3)} if arm == "on" else {base}
        check(restored in possible, "restored rows inconsistent with the shared checkpoint")
        check(c["completed"] <= 2 and c["deferred"] <= 2, "too many followers for a three-client wave")
    if wave in STRESS:
        e = row["evidence"]["predecessor"]
        check(e["started"] == e["resident"] == 1 and e["elapsed_ms"] <= release and
              streams[0]["dispatch_ms"] <= e["elapsed_ms"] and e["elapsed_ms"] <= streams[0]["done_ms"],
              "missing predecessor at follower dispatch")
        check(e["decoding" if wave == "active-decoder" else "prefilling"] == 1, "incorrect predecessor phase")
        if wave in ("active-decoder", "long-prose"):
            seen = row["evidence"]["overlap"]
            check(c["observed_overlap_rows"] >= 8192, "bypass cohort lacked a matching pending draft-mode checkpoint")
            check(seen["started"] == seen["resident"] == len(streams) and seen["prefilling"] >= 1 and
                  release <= seen["elapsed_ms"] <= streams[0]["done_ms"], "predecessor overlap unproven")
            if wave == "active-decoder":
                check(seen["decoding"] >= 1, "unrelated decode overlap unproven")
        if wave == "long-prose":
            check(all(r["tools"] == 0 for r in streams) and streams[0]["max_tokens"] > 512 and
                  streams[0]["usage"]["completion_tokens"] > 512 and all(r["max_tokens"] <= 512 for r in streams[1:]),
                  "long prose donor not established")
        elif wave == "cancel-donor":
            seen = row["evidence"]["at_cancel"]
            check(release <= seen["elapsed_ms"] <= streams[0]["done_ms"] and seen["prefilling"] >= 1,
                  "missing prefill at disconnect")
            if arm == "on":
                check(seen["started"] == seen["resident"] == seen["prefilling"] == 1 and
                      seen["waiting"] == len(streams)-1 and c["deferred"] == c["interrupted"] == len(streams)-1,
                      "donor disconnect did not interrupt two live holds")
            else:
                check(seen["started"] == seen["resident"] == seen["prefilling"] == len(streams),
                      "control donor and followers were not all prefilling at disconnect")
    return issues


def compare(paths):
    arms = []
    for path, arm in zip(paths, ("off", "on", "off"), strict=True):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if [(r["wave"], r["repeat"]) for r in rows] != PROTOCOL:
            raise ValueError(f"incomplete or unordered protocol in {path}")
        if len({r["max_wait_ms"] for r in rows}) != 1:
            raise ValueError(f"wait setting changed during {path}")
        arms.append(rows)
    results = []
    for triple in zip(*arms, strict=True):
        wave, repeat = triple[0]["wave"], triple[0]["repeat"]
        errors = [validate(r, arm) for r, arm in zip(triple, ("off", "on", "off"))]
        if errors != [r["protocol_errors"] for r in triple]:
            raise ValueError(f"recorded protocol status disagrees with receipts for {wave} {repeat}")
        differences = {}
        for a, b, pair in ((0, 2, "off_off"), (0, 1, "before_on"), (1, 2, "on_after")):
            for old, new in zip(triple[a]["streams"], triple[b]["streams"], strict=True):
                if (old["case"], old["request_sha256"]) != (new["case"], new["request_sha256"]):
                    raise ValueError(f"different request in {wave} {repeat}")
                if not old.get("cancelled") and not new.get("cancelled"):
                    fields = [k for k in FIELDS if old[k] != new[k]]
                    if fields:
                        differences.setdefault(pair, {})[old["case"]] = fields
        first, last = [], []
        for r in triple:
            cohort = r["streams"][int(wave in STRESS):]
            first.append(median(s["first_ms"] - r["cohort_release_ms"] for s in cohort))
            last.append(max(s["done_ms"] - r["cohort_release_ms"] for s in cohort))
        results.append(dict(wave=wave, repeat=repeat, protocol_errors=errors, differences=differences,
                            wave_ms=[r["wave_ms"] for r in triple], cohort_median_first_ms=first,
                            cohort_last_done_ms=last, mean_wait_ms=[r["counters"]["wait_us"] / (1000 * r["counters"]["deferred"])
                               if r["counters"]["deferred"] else None for r in triple],
                            counters=[r["counters"] for r in triple]))
    shared = [r for r in results if r["wave"] in ("shared", "partial")]
    gain = [r["wave"] for r in shared if r["counters"][1]["completed"] > 0 and
            r["counters"][1]["prefix_reused_tokens"] > max(r["counters"][i]["prefix_reused_tokens"] for i in (0, 2))]
    return dict(arm_order=["before-off", "on", "after-off"], protocol_valid=all(not any(r["protocol_errors"]) for r in results),
                outputs_identical=all(not r["differences"] for r in results),
                native_reuse_demonstrated=set(gain) == {"shared", "partial"}, waves=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="?", type=Path)
    parser.add_argument("arm", nargs="?", choices=("off", "on"))
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--compare", nargs=3, type=Path, metavar=("OFF_BEFORE", "ON", "OFF_AFTER"))
    args = parser.parse_args()
    if args.compare:
        if args.captures or args.arm:
            parser.error("choose comparison or a live arm")
        report = compare(args.compare)
        print(json.dumps(report, indent=2))
        return 0 if all(report[k] for k in ("protocol_valid", "outputs_identical", "native_reuse_demonstrated")) else 1
    if not args.captures or not args.arm:
        parser.error("a capture directory and arm are required")
    key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
    valid = True
    for wave, repeat in PROTOCOL:
        row = run_wave(args.base, key, args.captures, args.arm, wave, repeat)
        row["protocol_errors"] = validate(row, args.arm)
        valid = valid and not row["protocol_errors"]
        print(json.dumps(row), flush=True)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
