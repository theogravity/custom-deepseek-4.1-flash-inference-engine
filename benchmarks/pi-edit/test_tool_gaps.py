"""CPU-only regression tests for Pi tool-gap accounting and replay scheduling."""

import io
import json
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import replay_gaps
from tool_gaps import measurement, transitions
from trial import digest


def turn(number, prompt_tokens=32256, completion_tokens=513):
    tick = 1_000_000_000 * number
    return dict(turn=number, finish="tool_calls" if number == 1 else "stop",
                done=True, request_received_ns=tick, first_event_ns=tick+10,
                done_flushed_ns=tick+100, emitted_tool_ids=["call"], returned_tool_ids=["call"],
                max_tokens=None, usage=dict(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))


class ToolGapTests(unittest.TestCase):
    def test_committed_history_excludes_eos(self):
        consumer = turn(2)
        at_cap = transitions([turn(1), consumer])[0]
        self.assertEqual(at_cap["history_tokens"], 32768)
        self.assertFalse(at_cap["length_above_cap"])
        self.assertTrue(at_cap["at_least_512_committed"])
        self.assertTrue(at_cap["below_generation_limit"])
        self.assertFalse(transitions([turn(1, completion_tokens=512), consumer])[0]["at_least_512_committed"])
        self.assertTrue(transitions([turn(1, prompt_tokens=32257), consumer])[0]["length_above_cap"])
        self.assertFalse(transitions([turn(1) | {"max_tokens": 513}, consumer])[0]["below_generation_limit"])

    def test_incomplete_consumer_retains_gap(self):
        run = dict(turns=[turn(1), turn(2) | {"done": False, "first_event_ns": None}],
                   passed=True, workflow=True)
        result = measurement(run)
        self.assertTrue(result["transitions"][0]["measured"])
        self.assertIsNone(result["transitions"][0]["next_first_event_ms"])
        self.assertFalse(result["measurement_valid"])
        run["turns"][1]["returned_tool_ids"] = ["unrelated"]
        self.assertFalse(measurement(run)["transitions"][0]["measured"])

    def test_tool_consumer_can_start_before_foreground_requests_finish(self):
        busy = threading.Event()
        consumed = threading.Event()
        assistant = dict(role="assistant", content=None, reasoning_content="reason",
                         tool_calls=[dict(function=dict(name="bash", arguments='{"command":"pwd"}'))])
        bodies = [dict(messages=[dict(role="user", content="task")]),
                  dict(messages=[assistant, dict(role="tool", content="result")])]
        rows = [turn(1), turn(2)]
        expected = replay_gaps.recorded_assistant(bodies[1])

        def stream(base, key, payload):
            number = len(json.loads(payload)["messages"])
            if number == 2:
                self.assertTrue(busy.wait(2))
                consumed.set()
            tick = time.monotonic_ns()
            return dict(expected, usage=rows[number-1]["usage"], finish=rows[number-1]["finish"],
                        start_ns=tick, done_ns=tick)

        def probes(*args):
            tick = time.monotonic_ns()
            busy.set()
            self.assertTrue(consumed.wait(2), "probe completion blocked the tool consumer")
            return [dict(start_ns=tick)] * 6

        with TemporaryDirectory() as temp:
            path = Path(temp)
            for row, body in zip(rows, bodies):
                row["request_sha256"] = digest(json.dumps(body, sort_keys=True).encode())
                (path / f'{row["turn"]}.json').write_text(json.dumps(body))
            receipt = path / "trial.json"
            receipt.write_text(json.dumps(dict(trial=dict(turns=rows, passed=True, workflow=True, instance="test"))))
            args = SimpleNamespace(base="mock", trial=receipt, requests=path, probe_after_turn=[1],
                                   probe_at_ms=1, occupied_gap_ms=2)
            output = io.StringIO()
            with patch.object(replay_gaps, "stream", stream), patch.object(replay_gaps, "probes", probes), \
                 patch.object(replay_gaps, "at"), patch.object(replay_gaps, "idle_tokens", return_value=0), \
                 redirect_stdout(output):
                replay_gaps.replay(args, "unused")
            first, second = map(json.loads, output.getvalue().splitlines())
            self.assertEqual(first["source_differences"], [])
            self.assertEqual(len(second["foreground_probes"]), 6)


if __name__ == "__main__":
    unittest.main()
