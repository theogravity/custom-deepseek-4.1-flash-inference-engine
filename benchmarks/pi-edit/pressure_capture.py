"""Optional private wire capture at the Pi benchmark's upstream forwarding boundary."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from urllib.request import urlopen


_roots = {}
_lock = threading.Lock()


def _claim(root, phase, case, turn):
    # One process owns a newly created dataset. Distinct phases and cases may
    # share its boot, but a second session cannot silently restart the same case.
    owner = (os.getpid(), root)
    with _lock:
        if owner not in _roots:
            root.mkdir(mode=0o700)
            _roots[owner] = set()
        key = (phase, case, turn)
        if key in _roots[owner]:
            raise ValueError("duplicate phase, case and turn in pressure capture")
        _roots[owner].add(key)


def _private_file(path):
    return open(path, "xb", buffering=0, opener=lambda name, flags: os.open(name, flags, 0o600))


def _json(path, obj):
    with _private_file(path) as f:
        f.write(json.dumps(obj).encode() + b"\n")


@contextmanager
def _captured(req, case, turn, root):
    phase = "reference" if case.reference else "ordinary"
    _claim(root, phase, case.implementation, turn)
    pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    body = req.data
    with _private_file(pending / "request.body") as file:
        file.write(body)
    tick = time.monotonic_ns()
    dest = root / str(tick)
    _json(pending / "meta.json", dict(dispatch_ns=tick, realtime_ns=time.time_ns(),
          phase=phase, case=case.implementation, turn=turn, bytes=len(body), sha256=hashlib.sha256(body).hexdigest()))
    done = False
    with _private_file(pending / "response.sse") as recorded, _private_file(pending / "send.ns") as send:
        send.write(str(time.monotonic_ns()).encode())
        pending.rename(dest)
        with urlopen(req, timeout=180) as response:
            def lines():
                nonlocal done
                for line in response:
                    recorded.write(line)
                    if line.startswith(b"data:") and line[5:].strip() == b"[DONE]":
                        done = True
                    yield line
            yield lines()
    if done:
        _json(dest / "complete.tmp", dict(completed_ns=time.monotonic_ns(), done=True))
        (dest / "complete.tmp").rename(dest / "complete.json")


def open_request(req, case, turn):
    directory = os.environ.get("DS4_PI_PRESSURE_CAPTURE_DIR")
    if directory:
        return _captured(req, case, turn, Path(directory).absolute())
    return urlopen(req, timeout=180)
