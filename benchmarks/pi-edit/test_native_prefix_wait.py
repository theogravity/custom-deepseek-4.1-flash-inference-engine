import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import native_prefix_wait as bench


def row(arm, wave, repeat=0):
    cases = bench.cases_for(wave)
    c = dict.fromkeys(bench.COUNTERS, 0)
    c.update(requests_started=len(cases), prefix_reused_tokens=0,
             observed_overlap_rows=49152 if wave in ("active-decoder", "long-prose") else 0)
    if arm == "on":
        c["bypassed"] = len(cases)
        if wave in ("shared", "partial", "cancel-donor"):
            c.update(deferred=2, matched_rows=98304, bypassed=1, wait_us=240000,
                     interrupted=2 if wave == "cancel-donor" else 0,
                     completed=0 if wave == "cancel-donor" else 2)
    if wave == "warm":
        c["prefix_reused_tokens"] = 3 * 640
    if wave == "partial":
        c["prefix_reused_tokens"] = 73728 + c["completed"] * 24576
    if wave == "shared":
        c["prefix_reused_tokens"] = c["completed"] * 49152
    streams = []
    for i, case in enumerate(cases):
        tools = 0 if wave == "long-prose" or case == "unrelated-decoder" else 4
        r = dict(case=case, request_sha256=str(i) * 64, dispatch_ms=3 if wave not in bench.STRESS or i == 0 else 31,
                 done_ms=90, max_tokens=(1024 if i == 0 else 32) if not tools else 64000, tools=tools)
        if wave == "cancel-donor" and i == 0:
            r["cancelled"] = True
        else:
            r.update(dict.fromkeys(bench.FIELDS[2:], "e" * 64))
            r.update(first_ms=46, finish="tool_calls" if tools else "length",
                     usage={"prompt_tokens": 641, "completion_tokens": 600 if i == 0 and not tools else 2})
        streams.append(r)
    evidence = {}
    if wave in bench.STRESS:
        evidence["predecessor"] = dict(started=1, resident=1, elapsed_ms=19, decoding=int(wave == "active-decoder"),
                                       prefilling=int(wave != "active-decoder"))
        if wave == "cancel-donor":
            n = 1 if arm == "on" else 3
            evidence["at_cancel"] = dict(started=n, resident=n, elapsed_ms=47, prefilling=n, waiting=3-n)
        else:
            evidence["overlap"] = dict(started=len(cases), resident=len(cases), elapsed_ms=47, decoding=1, prefilling=1)
    item = dict(wave=wave, repeat=repeat, arm=arm, max_wait_ms=10000 if arm == "on" else 0,
                streams=streams, wave_ms=90, evidence=evidence, counters=c, cohort_release_ms=29 if wave in bench.STRESS else 1)
    item["protocol_errors"] = bench.validate(item, arm)
    assert not item["protocol_errors"], item["protocol_errors"]
    return item


class NativeWaitTests(unittest.TestCase):
    def test_cancel_requires_held_followers_and_interruption(self):
        for arm, key, value in (("on", "waiting", 1), ("on", "started", 2), ("off", "prefilling", 2)):
            r = row(arm, "cancel-donor")
            r["evidence"]["at_cancel"][key] = value
            self.assertTrue(bench.validate(r, arm))
        r = row("on", "cancel-donor")
        r["counters"].update(completed=2, interrupted=0)
        self.assertTrue(bench.validate(r, "on"))

    def test_no_preselection_and_genuine_cold_bypass(self):
        r = row("on", "shared")
        r["streams"][1]["dispatch_ms"] = 69
        self.assertTrue(bench.validate(r, "on"))
        for wave in ("active-decoder", "long-prose"):
            r = row("on", wave)
            r["evidence"]["overlap"]["resident"] -= 1
            self.assertTrue(bench.validate(r, "on"))
            r = row("on", wave)
            r["counters"]["prefix_reused_tokens"] = 49152
            self.assertTrue(bench.validate(r, "on"))
            r = row("on", wave)
            r["counters"]["observed_overlap_rows"] = 8191
            self.assertTrue(bench.validate(r, "on"))
        r = row("on", "long-prose")
        r["streams"][0]["usage"]["completion_tokens"] = 512
        self.assertTrue(bench.validate(r, "on"))

    def test_payload_preserves_pi_budget_and_shared_prose_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = b"common reference " * 10
            for i, case in enumerate(bench.CASES):
                req = dict(model="fake", messages=[dict(role="system", content=f"Session {i:016x}\nsystem"),
                           dict(role="user", content=[dict(text=ref.decode()+case)])], max_tokens=64000, tools=[{}]*4)
                d = root / case
                (d / "requests").mkdir(parents=True)
                (d / "requests/1.json").write_text(json.dumps(req))
                (d / "trial.json").write_text(json.dumps(dict(reference_bytes=len(ref), reference_sha256=hashlib.sha256(ref).hexdigest(),
                    trial=dict(turns=[dict(request_sha256=hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest())]))))
            pi = json.loads(bench.request_body(root, bench.CASES[0], "shared", 0))
            self.assertEqual((pi["max_tokens"], len(pi["tools"])), (64000, 4))
            prose = [json.loads(bench.request_body(root, case, "long-prose", 0)) for case in bench.cases_for("long-prose")]
            self.assertEqual([p["max_tokens"] for p in prose], [1024, 32])
            self.assertEqual(prose[0]["messages"][0], prose[1]["messages"][0])
            for p in prose:
                self.assertNotIn("tools", p)
                self.assertTrue(p["messages"][1]["content"][0]["text"].encode().startswith(ref))

    def test_compare_refuses_incomplete_and_surfaces_output_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("before","candidate","after")]
            for path, arm in zip(paths, ("off","on","off")):
                items = [row(arm, name, repeat) for name,repeat in bench.PROTOCOL]
                path.write_text("\n".join(map(json.dumps, items)))
            report = bench.compare(paths)
            self.assertTrue(report["native_reuse_demonstrated"] and report["outputs_identical"] and report["protocol_valid"])
            candidate = [json.loads(s) for s in paths[1].read_text().splitlines()]
            candidate[0]["streams"][1]["tools_sha256"] = "f"*64
            paths[1].write_text("\n".join(map(json.dumps, candidate)))
            self.assertFalse(bench.compare(paths)["outputs_identical"])
            paths[1].write_text("\n".join(map(json.dumps, candidate[:-1])))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                bench.compare(paths)

    def test_ordinary_requests_use_one_common_barrier(self):
        counts = dict(requests_started=0, prefix_reused_tokens=0, prefix_overlap={"draft_mode_rows": 0})
        api = row("off","ordinary")["streams"][0]
        barriers = []
        def stream(base, key, body, barrier):
            barriers.append(barrier)
            barrier.wait(timeout=2)
            now = time.monotonic_ns()
            return {k: api[k] for k in bench.FIELDS} | dict(start_ns=now, done_ns=now+2000000, first_ms=1)
        wire = json.dumps(dict(max_tokens=64000, tools=[{}]*4)).encode()
        with patch.object(bench, "idle", side_effect=[counts, counts|dict(requests_started=3)]), \
             patch.object(bench, "stream", stream), patch.object(bench, "request_body", return_value=wire):
            result = bench.run_wave("", "", None, "off", "ordinary", 0)
        self.assertEqual(len(barriers), 3)
        self.assertTrue(all(b is barriers[0] for b in barriers))
        self.assertNotIn("donor", result)
        self.assertEqual(bench.validate(result,"off"), [])


if __name__ == "__main__":
    unittest.main()
