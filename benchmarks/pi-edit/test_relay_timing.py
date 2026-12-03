"""Exercise the HTTP handler through a loopback Unix socket without an inference service."""
from contextlib import contextmanager
from dataclasses import replace
import http.client
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

import trial
from relay_timing import RelayTiming


def event(delta=None, finish=None, **extra):
    data = dict(choices=[dict(delta=delta or {}, finish_reason=finish)]) | extra
    return b"data: " + json.dumps(data).encode() + b"\r\n\r\n"


DONE = b"data: [DONE]\r\n\r\n"
END = event(finish="stop", usage={"prompt_tokens": 6, "completion_tokens": 4}) + DONE


class RelayTest(unittest.TestCase):
    def relay(self, wire, timed=True, source=None):
        callbacks = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            case = replace(trial.EditCase(), relay_timing=RelayTiming(
                lambda turn, count, ns: callbacks.append((turn, count, ns)), True) if timed else None)
            @contextmanager
            def upstream(req, c, turn):
                self.request = req.data
                yield source if source is not None else io.BytesIO(wire)
            with trial.UnixServer(str(path/"relay"), trial.Handler) as server, patch.object(trial, "open_request", upstream):
                server.rows, server.case, server.work, server.session_id = [], case, case.fixture, "stable"
                server.key, server.observed, server.bodies = "fixture", {}, []
                thread = threading.Thread(target=server.handle_request)
                thread.start()
                conn = http.client.HTTPConnection("localhost", timeout=3)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn.sock:
                    conn.sock.connect(server.server_address)
                    body = dict(model=trial.model, stream=True, messages=[dict(role="user",content="sample")])
                    conn.request("POST", "/v1/chat/completions", json.dumps(body))
                    response = conn.getresponse()
                    self.assertEqual(response.read(), wire)
                thread.join(3)
                return server.rows[0], callbacks

    def test_frame_channel_stats_and_disabled_request_equivalence(self):
        wire = event({"role":"assistant"}) + event({"content":""}) + event({"tool_calls":[{"index":0}]})
        wire += event({"reasoning_content":"r"})
        wire += event(choices=[dict(delta={"content":" ", "reasoning_content":"r"}),
                               dict(delta={"content":"x","tool_calls":[{"function":{"name":"r"}}]})])
        wire += event({"tool_calls":[{"function":{"arguments":"{"}}]}) + event({"content":"y"}) + event(choices=[dict(index=1,finish_reason="stop",delta={})]) + END
        row, cb = self.relay(wire)
        data = self.request
        old, _ = self.relay(wire, False)
        self.assertEqual(self.request, data)
        for key in ("usage","finish","request_sha256","done"):
            self.assertEqual(old[key], row[key])
        self.assertNotIn("relay", old)
        r = row["relay"]
        self.assertTrue(r["complete"])
        self.assertEqual([(t,n) for t,n,_ in cb], [(1,1),(1,2)])
        self.assertEqual({k:s["count"] for k,s in r["channels"].items()},
                         {"visible":2,"reasoning":2,"tool_updates":2})
        visible = r["channels"]["visible"]
        self.assertGreater(visible["first_latency_ns"], r["first_any_latency_ns"])
        self.assertEqual(visible["max_gap_ns"], cb[1][2]-cb[0][2])
        self.assertLess(cb[-1][2], r["event_ns"][-1])

    def test_observing_an_ordinary_task_preserves_case_identity(self):
        ordinary = trial.EditCase()
        timed = replace(ordinary, relay_timing=RelayTiming(), red_snapshot_directory=Path("trial-private"))
        self.assertEqual(ordinary, timed)
        self.assertNotEqual(ordinary, replace(timed, reference="attached"))

    def test_legacy_null_packet_stops_before_forwarding(self):
        prefix = event({"content":"v"})
        with patch.object(trial.UnixServer,"handle_error") as handler:
            row,_ = self.relay(prefix, False, io.BytesIO(prefix+b"data: null\n\n"+END))
        handler.assert_called_once()
        self.assertFalse(row["done"])
        self.assertNotIn("wall_s",row)

    def test_tool_only_and_eof(self):
        wire = event({"tool_calls":[{"id":"abc"}]}) + event(finish="tool_calls",usage={"completion_tokens":2}) + DONE
        row, cb = self.relay(wire)
        self.assertFalse(cb)
        self.assertEqual(row["relay"]["channels"]["visible"],
                         dict(count=0,first_latency_ns=None,last_latency_ns=None,max_gap_ns=None))
        self.assertTrue(row["relay"]["complete"])
        for partial in (event({"content":"x"})[:-2], b"data: {bad}\n\n"+END, END+event({"content":"x"}),
                        event(finish="stop")+b"data: [DONE]\n", event({"content":[]})+END,
                        event(finish="stop")+event({"content":"x"})+END,
                        event({"content":"x"},finish="stop")+END):
            with self.subTest(partial=partial):
                row, cb = self.relay(partial)
                self.assertFalse(row["relay"]["complete"])
                self.assertFalse(cb)

    def test_no_early_trigger_and_multiline_packet(self):
        delimiter = threading.Event()
        observed = threading.Event()
        def chunks():
            yield b'data: {"choices":\n'
            yield b'data: [{"delta":{"content":"v"}}]}\n'
            self.assertFalse(observed.is_set())
            delimiter.set()
            yield b'\n'
            self.assertTrue(observed.is_set())
            yield from io.BytesIO(END)
        init = trial.ForwardedTurn
        class Check(init):
            def flushed(self,line):
                result = super().flushed(line)
                if self.receipt["channels"]["visible"]["count"]:
                    self_test.assertTrue(delimiter.is_set())
                    observed.set()
                return result
        self_test = self
        with patch.object(trial,"ForwardedTurn",Check):
            row,_ = self.relay(b'data: {"choices":\ndata: [{"delta":{"content":"v"}}]}\n\n'+END, source=chunks())
        self.assertTrue(row["relay"]["complete"])

if __name__ == "__main__":
    unittest.main()
