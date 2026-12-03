"""Validate round 47 receipts and compare each coordinated wave to both controls."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from prefix_overlap import CASES
from prefix_wait import protocol_errors, release_time


WAVES = [("ordinary", 0), ("distinct", 0)]
for repeat in range(len(CASES)):
    WAVES.extend([("shared", repeat), ("warm", repeat)])
WAVES.extend([("prime", 0), ("partial", 0), ("cancel", 0)])
FIELDS = ("finish", "usage", "visible_sha256", "reasoning_sha256", "tools_sha256")
MAX_DISPATCH_LAG_MS = 50


def read(path, mode, include_cancel=True):
    waves = [json.loads(line) for line in path.read_text().splitlines()]
    expected = WAVES if include_cancel else WAVES[:-1]
    if [(w["wave"], w["repeat"]) for w in waves] != expected:
        raise ValueError(f"incomplete or unordered waves in {path}")
    for w in waves:
        streams = w["streams"]
        cases = CASES[:1] if w["wave"] == "prime" else CASES
        if (w["mode"] != mode or [r["case"] for r in streams] != list(cases) or
                w["donor"] != cases[w["repeat"]] or w["counters"]["requests_started"] != len(cases)):
            raise ValueError(f"unexpected arm, donor, cases or admissions in {path}")
        for r in streams:
            if (not re.fullmatch("[0-9a-f]{64}", r["request_sha256"]) or
                    not all(math.isfinite(r[k]) for k in ("dispatch_ms", "done_ms")) or
                    not 0 <= r["dispatch_ms"] <= r["done_ms"]):
                raise ValueError("invalid request or timing")
            if w["wave"] == "cancel" and r["case"] == w["donor"]:
                if r.get("cancelled") is not True or r["observed_prefilling"] != 1 or "first_ms" in r:
                    raise ValueError("missing cancellation receipt")
            elif (r.get("cancelled") or not math.isfinite(r["first_ms"]) or
                  not r["dispatch_ms"] <= r["first_ms"] <= r["done_ms"] or
                  r["finish"] not in ("tool_calls", "stop", "length") or
                  min(r["usage"].get(k, 0) for k in ("completion_tokens", "prompt_tokens")) <= 0 or
                  not all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in FIELDS[2:])):
                raise ValueError("incomplete stream")
        if w["protocol_errors"] != protocol_errors(w):
            raise ValueError("recorded protocol status disagrees with dispatch or restore receipts")
        if not math.isfinite(w["wave_ms"]) or not math.isclose(w["wave_ms"], max(r["done_ms"] for r in streams)):
            raise ValueError("wave time excludes part of a client request")
    return waves


def compare(paths, mode="wait", include_cancel=True):
    names = ("before", mode, "after")
    arms = [read(p, policy, include_cancel) for p, policy in zip(paths, ("immediate", mode, "immediate"))]
    rows = []
    for a, b, c in zip(*arms):
        errors = {}
        for name, w in zip(names, (a, b, c)):
            problems = list(w["protocol_errors"])
            donor = next(r for r in w["streams"] if r["case"] == w["donor"])
            for r in w["streams"]:
                release = release_time(w, donor) if r["dispatch_reason"] == "released" else 0
                if r["dispatch_ms"] - release > MAX_DISPATCH_LAG_MS:
                    problems.append(f"{r['case']} dispatched over {MAX_DISPATCH_LAG_MS} ms late")
            if problems:
                errors[name] = problems
        row = dict(wave=a["wave"], repeat=a["repeat"], protocol_errors=errors,
                   wave_ms=[w["wave_ms"] for w in (a, b, c)],
                   restored=[w["counters"]["prefix_reused_tokens"] for w in (a, b, c)])
        row["median_first_ms"] = [median(r["first_ms"] for r in w["streams"] if not r.get("cancelled"))
                                  for w in (a, b, c)]
        row["differences"] = {}
        for left, right, name in ((a, c, "before_after"), (a, b, f"before_{mode}"), (b, c, f"{mode}_after")):
            for old, new in zip(left["streams"], right["streams"]):
                if old["request_sha256"] != new["request_sha256"]:
                    raise ValueError("request payload differs between boots")
                if not old.get("cancelled"):
                    diff = [k for k in FIELDS if old[k] != new[k]]
                    if diff:
                        row["differences"].setdefault(name, {})[old["case"]] = diff
        rows.append(row)
    return dict(arm_order=names, waves=rows,
                protocol_valid=all(not r["protocol_errors"] for r in rows),
                outputs_identical=all(not r["differences"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=3, metavar="RECEIPT",
                        help="three JSONL receipts in before, coordinated, after order")
    parser.add_argument("--mode", choices=("wait", "wait-finish"), default="wait")
    parser.add_argument("--skip-cancel", action="store_true", help="require the ten-wave protocol on every arm")
    args = parser.parse_args()
    result = compare(args.paths, args.mode, not args.skip_cancel)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["protocol_valid"] and result["outputs_identical"] else 1)
