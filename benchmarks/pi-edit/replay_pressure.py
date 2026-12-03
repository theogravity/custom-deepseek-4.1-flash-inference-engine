"""Replay every published Pi request from one native server boot at its captured pre-send offset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
from queue import SimpleQueue
import signal
import sys
import threading
import time
from urllib.parse import urlsplit

from replay_gaps import read_stream
from trial import digest


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fingerprint(result):
    keys = ("usage", "finish", "visible_sha256", "reasoning_sha256", "tools_sha256")
    return {k: result[k] for k in keys} | {
        "tool_names_sha256": digest(json.dumps(result["tool_names"]).encode()),
    }


@dataclass
class Record:
    source: dict
    body: bytes


def read_record(directory, source_clock):
    meta = json.loads((directory / "meta.json").read_bytes())
    body = (directory / "request.body").read_bytes()
    require(len(body) == meta["bytes"] and digest(body) == meta["sha256"], "body integrity failure")
    request = json.loads(body)
    require(isinstance(request, dict) and request.get("stream") is True and
            request.get("stream_options", {}).get("include_usage") is True, "invalid streaming request")
    dispatch = meta["dispatch_ns"]
    require(type(dispatch) is int and dispatch > 0, "invalid pre-send timestamp")
    stamp = int((directory / "send.ns").read_text()) if source_clock == "send.ns" else dispatch
    require(stamp >= dispatch, "invalid send marker")
    turn, phase, case = meta["turn"], meta["phase"], meta["case"]
    require(type(turn) is int and turn > 0 and phase in ("ordinary", "reference") and
            case in ("flags.go", "selfupdate.go", "variant.go"), "invalid Pi benchmark identifier")
    marker = directory / "complete.json"
    source = dict(phase=phase, case=case, turn=turn, bytes=len(body), request_sha256=meta["sha256"],
                  source_clock=source_clock, source_presend_ns=stamp, source_complete=marker.exists(),
                  source_completed_ns=None, original=None)
    if marker.exists():
        completed = json.loads(marker.read_bytes())
        end = completed["completed_ns"]
        require(completed["done"] is True and type(end) is int and end >= stamp, "invalid completion marker")
        with (directory / "response.sse").open("rb") as stream:
            source["original"] = fingerprint(read_stream(stream, 0, strict=True))
        source["source_completed_ns"] = end
    return Record(source, body)


def load_fixture(root):
    dirs = [d for d in root.iterdir() if d.name.isdecimal() and d.is_dir()]
    require(dirs, "empty fixture")
    clocks = {(d / "send.ns").exists() for d in dirs}
    require(len(clocks) == 1, "mixed pre-send clocks")
    clock = "send.ns" if clocks == {True} else "meta.dispatch_ns"
    rows = []
    for d in sorted(dirs, key=lambda d: int(d.name)):
        try:
            rows.append(read_record(d, clock))
        except (OSError, KeyError, AttributeError, TypeError, ValueError, OverflowError, RecursionError):
            # Parser errors can contain fragments of private JSON.
            raise ValueError(f"invalid capture record {d.name}") from None
    rows.sort(key=lambda r: r.source["source_presend_ns"])
    origin = rows[0].source["source_presend_ns"]
    last = {}
    for seq, row in enumerate(rows, 1):
        s = row.source
        prev = last.get((s["phase"], s["case"]))
        require(s["turn"] == (prev["turn"] + 1 if prev else 1), "missing or duplicated case turn")
        s.update(seq=seq, planned_offset_ns=s["source_presend_ns"] - origin,
                 previous_seq=prev["seq"] if prev else None)
        last[s["phase"], s["case"]] = s
    fixture_hash = digest(json.dumps([r.source for r in rows], sort_keys=True).encode())
    for row in rows:
        row.source["fixture_sha256"] = fixture_hash
    return rows


class HTTPFailure(Exception):
    def __init__(self, status):
        self.status = status


@contextmanager
def post(base, key, body, timeout):
    # A direct native connection avoids environment proxies and redirect forwarding.
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise HTTPFailure(response.status)
        require(response.getheader("Content-Type", "").split(";")[0].strip().lower() == "text/event-stream",
                "expected event stream")
        yield response
    finally:
        conn.close()


def emit(row):
    print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


def replay(rows, arm, base, key, timeout=180):
    # Keep stdout formatting/flushing out of the measured pre-send path.
    events = SimpleQueue()
    lock = threading.Lock()
    cancelled = threading.Event()
    active = set()
    started = set()
    failed = False
    origin = time.monotonic_ns()

    def one(record):
        s = record.source
        seq = s["seq"]
        identity = dict(arm=arm, seq=seq, fixture_sha256=s["fixture_sha256"], request_sha256=s["request_sha256"])
        with lock:
            if cancelled.is_set():
                return
            start = time.monotonic_ns()
            active.add(seq)
            started.add(seq)
            prev = s["previous_seq"]
            events.put(s | identity | dict(event="dispatch", replay_origin_ns=origin, start_ns=start,
                       lag_ns=start-origin-s["planned_offset_ns"], active_at_send=len(active),
                       previous_outstanding=prev in active, previous_started=prev in started))
        end = None

        def close_interval():
            nonlocal end
            with lock:
                if end is None:
                    end = time.monotonic_ns()
                    active.remove(seq)
                return end
        try:
            with post(base, key, record.body, timeout) as response:
                result = read_stream(response, start, strict=True, on_done=close_interval)
            actual = fingerprint(result)
            expected = s["original"]
            diff = [k for k in actual if expected[k] != actual[k]] if expected is not None else None
            outcome = "uncompared" if diff is None else ("different" if diff else "match")
            receipt = dict(outcome=outcome, actual=actual, source_differences=diff,
                           done_ns=result["done_ns"], first_ms=result["first_ms"])
        except HTTPFailure as e:
            receipt = dict(outcome="http_error", status=e.status)
        except (OSError, http.client.HTTPException):
            receipt = dict(outcome="transport_error")
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
            receipt = dict(outcome="protocol_error")
        finally:
            close_interval()
        events.put(identity | dict(event="completion", end_ns=end, completed_ns=time.monotonic_ns(), **receipt))

    def schedule():
        try:
            with ThreadPoolExecutor(max_workers=len(rows)) as pool:
                jobs = []
                for record in rows:
                    wait = (origin + record.source["planned_offset_ns"] - time.monotonic_ns()) / 1e9
                    if cancelled.wait(max(0, wait)):
                        break
                    jobs.append(pool.submit(one, record))
                for job in jobs:
                    job.result()
        except Exception:
            events.put(False)
        finally:
            events.put(None)

    thread = threading.Thread(target=schedule)
    thread.start()
    try:
        while (row := events.get()) is not None:
            if row is False:
                failed = True
            else:
                emit(row)
                failed |= row.get("outcome") in ("http_error", "transport_error", "protocol_error")
    finally:
        with lock:
            cancelled.set()
        thread.join()
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="private capture root from one server boot")
    parser.add_argument("--inspect", action="store_true", help="validate offline and emit source fingerprints")
    parser.add_argument("--arm", default="replay", help="arm label in JSONL receipts")
    parser.add_argument("--base", default="http://127.0.0.1:8001", help="loopback native HTTP server")
    parser.add_argument("--timeout", type=int, default=180, help="per-socket-operation timeout in seconds")
    args = parser.parse_args()
    try:
        rows = load_fixture(args.fixture)
    except OSError:
        parser.exit(2, "cannot read fixture\n")
    except ValueError as e:
        parser.exit(2, str(e) + "\n")
    if args.inspect:
        for row in rows:
            emit(row.source | dict(event="source"))
        return 0
    base = urlsplit(args.base)
    if not (base.scheme == "http" and base.hostname in ("127.0.0.1", "localhost", "::1")
            and not base.username and not base.password and base.path in ("", "/") and
            not base.query and not base.fragment and args.timeout > 0):
        parser.error("expected a local native HTTP base and a positive timeout")
    key = os.environ.get("API_KEY")
    if not key:
        parser.error("API_KEY is required for replay")
    return replay(rows, args.arm, base, key, args.timeout)


if __name__ == "__main__":
    # Like SIGTERM from the guard, Ctrl-C closes every local socket immediately,
    # including reads blocked inside HTTPConnection. Each prior receipt was flushed.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    sys.exit(main())
