"""Offline tests for exact outgoing bytes, independent sends, certified streams and redaction."""
from contextlib import contextmanager
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import os
import stat
import select
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import Request
import unittest
from unittest.mock import MagicMock, patch

import replay_pressure as rp
import pressure_capture as capture


def sse(tool_id="id-private", args='{"cmd":"private output","a":2}', reason="private reasoning"):
    call = dict(index=0, id=tool_id, function=dict(name="private-tool", arguments=args))
    packets = [dict(choices=[dict(index=0, delta=dict(reasoning_content=reason))]),
               dict(choices=[dict(index=0, delta=dict(tool_calls=[call]))]),
               dict(choices=[dict(index=0, delta={}, finish_reason="tool_calls")]),
               dict(choices=[], usage=dict(prompt_tokens=20, completion_tokens=10, total_tokens=30))]
    return b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in packets) + b"data: [DONE]\n\n"


def record(root, tick, turn, *, answer=None, clock=None, case="flags.go"):
    dest = root / str(tick)
    dest.mkdir()
    payload = dict(stream=True, stream_options=dict(include_usage=True),
                   messages=[dict(role="user", content="private user")], test_turn=turn)
    body = (json.dumps(payload, indent=3) + "\n").encode()
    (dest / "request.body").write_bytes(body)
    (dest / "meta.json").write_text(json.dumps(dict(dispatch_ns=tick, turn=turn, phase="ordinary",
          case=case, bytes=len(body), sha256=rp.digest(body))))
    if clock is not None:
        (dest / "send.ns").write_text(str(clock))
    (dest / "response.sse").write_bytes(answer if answer else b"data: private partial input")
    if answer is not None:
        (dest / "complete.json").write_text(json.dumps(dict(done=True, completed_ns=(clock or tick)+1)))
    return body


class ReplayPressureTests(unittest.TestCase):
    def test_preload_clock_and_partial(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = record(root, 15, 1, answer=sse(), clock=27)
            second = record(root, 10, 1, clock=35, case="variant.go")
            rows = rp.load_fixture(root)
            self.assertEqual([r.body for r in rows], [first, second])
            self.assertEqual([r.source["planned_offset_ns"] for r in rows], [0, 8])
            self.assertEqual([r.source["source_clock"] for r in rows], ["send.ns"] * 2)
            self.assertIsNone(rows[1].source["original"])
            self.assertFalse(rows[1].source["source_complete"])
            (root / "10" / "send.ns").unlink()
            with self.assertRaisesRegex(ValueError, "mixed pre-send clocks"):
                rp.load_fixture(root)
            (root / "15" / "send.ns").unlink()
            (root / "10" / "request.body").write_bytes(first + b" ")
            with self.assertRaisesRegex(ValueError, "^invalid capture record 10$"):
                rp.load_fixture(root)

    def test_protocol_does_not_disclose_contents_or_certify_partial(self):
        invalid = [sse().split(b"data: [DONE]")[0], sse() + b"data: private-output\n",
                   sse(args="BAD private-args"), sse().replace(b'"completion_tokens": 10', b'"completion_tokens": -1'),
                   sse().replace(b'"finish_reason": "tool_calls"', b'"finish_reason": "private-value"')]
        for data in invalid:
            with self.subTest(), TemporaryDirectory() as tmp:
                record(Path(tmp), 5, 1, answer=data)
                with self.assertRaisesRegex(ValueError, "^invalid capture record 5$"):
                    rp.load_fixture(Path(tmp))

    def test_native_frame_boundaries_order_and_canonical_arguments(self):
        valid = sse()
        frames = valid.split(b"\n\n")
        invalid = {
            "missing event delimiters": valid.replace(b"\n\n", b"\n"),
            "unterminated DONE line": valid.rstrip(),
            "unterminated DONE frame": valid[:-1],
            "post-DONE error": valid + b'data: {"error":"private-late"}\n\n',
            "post-DONE partial": valid + b'data: ',
            "usage before content": b"\n\n".join([frames[3], *frames[:3], *frames[4:]]),
            "tool argument NaN": sse(args='{"a":NaN}'),
            "duplicate argument key": sse(args='{"a":1,"a":2}'),
            "nested duplicate": sse(args='{"a":{"b":1,"b":2}}'),
        }
        for defect, data in invalid.items():
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                rp.read_stream(io.BytesIO(data), 0, strict=True)
        # Native keep-alives use SSE comments. Both LF and CRLF delimiters work.
        stream = (b": heartbeat\n\n" + valid).replace(b"\n", b"\r\n")
        self.assertEqual(rp.read_stream(io.BytesIO(stream), 0, strict=True)["finish"], "tool_calls")
        with TemporaryDirectory() as tmp:
            record(Path(tmp), 1, 1)
            rows = rp.load_fixture(Path(tmp))
        receipts = []
        with patch.object(rp, "post", return_value=io.BytesIO(invalid["post-DONE error"])), \
             patch.object(rp, "emit", receipts.append):
            self.assertEqual(rp.replay(rows, "arm", None, "key"), 1)
        self.assertEqual(receipts[-1]["outcome"], "protocol_error")
        self.assertNotIn("private-late", json.dumps(receipts))

    def test_native_immediate_eos(self):
        frames = sse().split(b"\n\n")
        initial = b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}'
        raw = b"\n\n".join([initial, frames[2].replace(b"tool_calls", b"stop"), *frames[3:]])
        result = rp.read_stream(io.BytesIO(raw), 0, strict=True)
        self.assertEqual(result["finish"], "stop")
        self.assertEqual(result["visible_sha256"], rp.digest(b""))
        self.assertIsNone(result["first_ms"])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            rp.read_stream(io.BytesIO(raw), 0)

    def test_end_timestamp_and_active_set_have_the_same_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record(root, 1, 1)
            record(root, 20_000_001, 2)
            rows = rp.load_fixture(root)
        receipts, parser = [], rp.read_stream
        second_dispatch = threading.Event()

        def emit(row):
            receipts.append(row)
            if row["event"] == "dispatch" and row["seq"] == 2:
                second_dispatch.set()

        @contextmanager
        def fake_post(base, key, body, timeout):
            response = io.BytesIO(sse())
            response.turn = json.loads(body)["test_turn"]
            yield response

        def read(response, start, *, strict, on_done):
            def preempted(*args):
                if response.turn == 1:
                    self.assertTrue(second_dispatch.wait(2))
                return on_done(*args)
            return parser(response, start, strict=strict, on_done=preempted)

        with patch.object(rp, "read_stream", read), patch.object(rp, "post", fake_post), \
             patch.object(rp, "emit", emit):
            self.assertEqual(rp.replay(rows, "test", None, "key"), 0)
        starts = {r["seq"]: r for r in receipts if r["event"] == "dispatch"}
        ends = {r["seq"]: r for r in receipts if r["event"] == "completion"}
        self.assertTrue(starts[2]["previous_outstanding"])
        self.assertEqual(starts[2]["active_at_send"], 2)
        self.assertGreater(ends[1]["done_ns"], starts[2]["start_ns"])
        for row in ends.values():
            self.assertEqual(row["done_ns"], row["end_ns"])
            self.assertGreaterEqual(row["completed_ns"], row["end_ns"])

    def test_exact_bytes_independent_dispatch_incremental_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            body1 = record(root, 1, 1, answer=sse())
            body2 = record(root, 20_000_001, 2, answer=sse())
            body3 = record(root, 40_000_001, 3)
            rows = rp.load_fixture(root)
        sent = []
        receipts = []
        second_receipt = threading.Event()
        def emit(row):
            receipts.append(row)
            if row["event"] == "completion" and row["seq"] == 2:
                second_receipt.set()

        @contextmanager
        def fake_post(base, key, body, timeout):
            sent.append(body)
            if body == body1:
                self.assertTrue(second_receipt.wait(2), "slow first reply blocked subsequent sends or receipts")
            data = sse(tool_id="NEW", args='{"a":2, "cmd": "private output"}',
                       reason="different private reasoning" if body == body2 else "private reasoning")
            yield io.BytesIO(data)

        with patch.object(rp, "post", fake_post), patch.object(rp, "emit", emit):
            self.assertEqual(rp.replay(rows, "test", None, "private-api-key"), 0)
        self.assertEqual(sent, [body1, body2, body3])
        starts = [r for r in receipts if r["event"] == "dispatch"]
        ends = {r["seq"]: r for r in receipts if r["event"] == "completion"}
        self.assertEqual([r["planned_offset_ns"] for r in starts], [0, 20_000_000, 40_000_000])
        for row in starts:
            self.assertEqual(row["lag_ns"], row["start_ns"] - row["replay_origin_ns"] - row["planned_offset_ns"])
            self.assertGreaterEqual(row["lag_ns"], 0)
        self.assertTrue(starts[1]["previous_outstanding"])
        self.assertGreaterEqual(starts[1]["active_at_send"], 2)
        self.assertGreater(ends[1]["done_ns"], ends[2]["completed_ns"])
        self.assertEqual([ends[n]["outcome"] for n in (1, 2, 3)], ["match", "different", "uncompared"])
        self.assertEqual(ends[2]["source_differences"], ["reasoning_sha256"])
        self.assertNotIn("private", json.dumps(receipts))

    def test_interrupted_writer_cancels_future_schedule(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record(root, 1, 1)
            record(root, 2_000_000_001, 2)
            rows = rp.load_fixture(root)
        sent = []
        @contextmanager
        def fake_post(base, key, body, timeout):
            sent.append(body)
            yield io.BytesIO(sse())

        def interrupt(row):
            if row["event"] == "completion":
                raise KeyboardInterrupt

        with patch.object(rp, "post", fake_post), patch.object(rp, "emit", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                rp.replay(rows, "test", None, "key")
        self.assertEqual(sent, [rows[0].body])

    def test_cli_termination_closes_blocked_worker_before_next_send(self):
        # Exercise the real CLI entry point and signal handling, with an HTTP
        # double that records the exact send and then blocks awaiting headers.
        script = """
import http.client, runpy, sys, threading
from pathlib import Path
script, marker, fixture = sys.argv[1:]
class Blocked:
    def __init__(self, *args, **kwargs): pass
    def request(self, *args, **kwargs):
        with Path(marker).open("ab") as f: f.write(b"send\\n")
    def getresponse(self): threading.Event().wait(60)
    def close(self): pass
http.client.HTTPConnection = Blocked
sys.path.insert(0, str(Path(script).parent))
sys.argv = [script, fixture]
runpy.run_path(script, run_name="__main__")
"""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), TemporaryDirectory() as tmp:
                root = Path(tmp)
                record(root, 1, 1)
                record(root, 4_000_000_001, 2)
                marker = root / "sends"
                child = subprocess.Popen([sys.executable, "-c", script, rp.__file__, str(marker), str(root)],
                        env=os.environ | {"API_KEY": "test"}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    deadline = time.monotonic() + 3
                    while not (marker.exists() and marker.stat().st_size) and child.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.005)
                    self.assertTrue(marker.exists(), "CLI never attempted the mocked POST")
                    self.assertTrue(select.select([child.stdout], [], [], 2)[0], "missing flushed dispatch")
                    first = json.loads(child.stdout.readline())
                    self.assertEqual((first["event"], first["seq"]), ("dispatch", 1))
                    child.send_signal(sig)
                    stdout, stderr = child.communicate(timeout=2)
                    self.assertEqual(child.returncode, -sig, stderr)
                    self.assertEqual(marker.read_bytes(), b"send\n")
                    self.assertTrue(all(json.loads(line)["seq"] == 1 for line in stdout.splitlines()))
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.communicate()

    def test_direct_native_post_and_default_capture_forwarder(self):
        base = urlsplit("http://127.0.0.1:8001")
        payload = b' { "exact": true } '
        reply = MagicMock()
        reply.status = 200
        reply.getheader.return_value = "text/event-stream; charset=utf-8"
        with patch.object(rp.http.client, "HTTPConnection") as connection:
            conn = connection.return_value
            conn.getresponse.return_value = reply
            with rp.post(base, "private-key", payload, 17) as received:
                self.assertIs(received, reply)
            connection.assert_called_once_with("127.0.0.1", 8001, timeout=17)
            conn.request.assert_called_once_with("POST", "/v1/chat/completions", body=payload,
                    headers={"Authorization": "Bearer private-key", "Content-Type": "application/json"})
            reply.status = 302
            with self.assertRaises(rp.HTTPFailure):
                with rp.post(base, "private-key", payload, 17):
                    pass
            self.assertEqual(conn.close.call_count, 2)
        req = Request(base.geturl(), data=payload)
        with patch.dict(os.environ, {"DS4_PI_PRESSURE_CAPTURE_DIR": ""}), patch.object(capture, "urlopen") as forward:
            self.assertIs(capture.open_request(req, None, 1), forward.return_value)
            forward.assert_called_once_with(req, timeout=180)

    def test_capture_publication_interruption_privacy_and_ownership(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            body = b'{"stream":true,"stream_options":{"include_usage":true}}'
            req = Request("http://localhost", data=body, headers={"Authorization": "private-key"})
            case = SimpleNamespace(reference="", implementation="flags.go")
            with patch.dict(os.environ, {"DS4_PI_PRESSURE_CAPTURE_DIR": str(root)}):
                with patch.object(capture, "urlopen", return_value=io.BytesIO(sse())):
                    with capture.open_request(req, case, 1) as response:
                        self.assertEqual(b"".join(response), sse())
                case.reference = "private shared reference"
                with patch.object(capture, "urlopen", return_value=io.BytesIO(sse())):
                    with self.assertRaises(InterruptedError):
                        with capture.open_request(req, case, 1) as response:
                            first_line = next(response)
                            raise InterruptedError
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    with capture.open_request(req, case, 1):
                        pass
                with patch.dict(capture._roots, clear=True):
                    with self.assertRaises(FileExistsError):
                        with capture.open_request(req, case, 2):
                            pass
            ordinary, partial = rp.load_fixture(root)
            self.assertEqual(ordinary.body, body)
            self.assertTrue(ordinary.source["source_complete"])
            self.assertFalse(partial.source["source_complete"])
            self.assertEqual(partial.source["source_clock"], "send.ns")
            self.assertIsNone(partial.source["previous_seq"])
            self.assertEqual([f.read_bytes() for f in root.glob("*/response.sse")
                              if not (f.parent / "complete.json").exists()], [first_line])
            for path in [root, *root.rglob("*")]:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
                if path.is_file():
                    self.assertNotIn(b"private-key", path.read_bytes())

    def test_transport_http_and_protocol_errors_still_finish_next_turn(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(1, 5):
                record(root, i, i)
            rows = rp.load_fixture(root)
        @contextmanager
        def failing(base, key, body, timeout):
            i = json.loads(body)["test_turn"]
            if i == 1:
                raise rp.HTTPFailure(503)
            if i == 2:
                raise OSError("private message")
            if i == 3:
                yield io.BytesIO(b'data: {"error":"private message"}')
            else:
                yield io.BytesIO(sse())
        receipts = []
        with patch.object(rp, "post", failing), patch.object(rp, "emit", receipts.append):
            self.assertEqual(rp.replay(rows, "test", None, "private-api-key"), 1)
        outcomes = sorted((r["seq"], r["outcome"]) for r in receipts if r["event"] == "completion")
        self.assertEqual([v for _, v in outcomes], ["http_error", "transport_error", "protocol_error", "uncompared"])
        starts = {r["seq"]: r["start_ns"] for r in receipts if r["event"] == "dispatch"}
        for row in receipts:
            if row["event"] == "completion":
                self.assertGreaterEqual(row["end_ns"], starts[row["seq"]])
                self.assertGreaterEqual(row["completed_ns"], row["end_ns"])
        self.assertNotIn("private", json.dumps(receipts))


if __name__ == "__main__":
    unittest.main()
