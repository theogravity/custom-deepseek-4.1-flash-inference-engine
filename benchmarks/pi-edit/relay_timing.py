"""Opt-in monotonic measurements at full SSE event flushes on the Pi-facing socket."""

from dataclasses import dataclass
import json
import time
from typing import Callable


@dataclass(frozen=True)
class RelayTiming:
    """The optional callback runs on the relay thread. Use it only to signal a local worker."""
    on_visible: Callable[[int, int, int], None] | None = None
    keep_event_times: bool = False


class ForwardedTurn:
    def __init__(self, row, options):
        self.row = row
        self.options = options
        self.data = []
        self.done = False
        self.finished_choices = set()
        self.seen_choices = set()
        self.usage = False
        self.last = {}
        self.receipt = dict(boundary="pi_socket_after_sse_delimiter_flush", complete=False,
                            first_any_latency_ns=None, issue=None, channels={})
        for name in ("reasoning", "visible", "tool_updates"):
            self.receipt["channels"][name] = dict(count=0, first_latency_ns=None,
                                                  last_latency_ns=None, max_gap_ns=None)
        if options.keep_event_times:
            self.receipt["event_ns"] = []
        row["relay"] = self.receipt

    def invalid(self, reason):
        if self.receipt["issue"] is None:
            self.receipt["issue"] = reason

    def flushed(self, line, clock=time.monotonic_ns):
        """Return (packet, DONE) at the boundary. SSE comments and empty events have no effect."""
        if line not in (b"\n", b"\r\n", b"\r"):
            field, colon, value = line.rstrip(b"\r\n").partition(b":")
            if field == b"data":
                self.data.append(value.removeprefix(b" ") if colon else b"")
            return None, False
        if not self.data:
            return None, False
        stamp = clock()
        data = b"\n".join(self.data)
        self.data.clear()
        if self.options.keep_event_times:
            self.receipt["event_ns"].append(stamp)
        if self.done:
            self.invalid("data_after_done")
            return None, False
        if data.strip() == b"[DONE]":
            self.done = True
            return None, True
        try:
            packet = json.loads(data)
            if not isinstance(packet, dict) or not isinstance(packet.get("choices"), list) or "error" in packet:
                raise ValueError
            if self.usage:
                raise ValueError
            if packet.get("usage") is not None:
                if not isinstance(packet["usage"], dict):
                    raise ValueError
                self.usage = True
            emitted = set()
            for pos, choice in enumerate(packet["choices"]):
                if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                    raise ValueError
                index = choice.get("index", pos)
                if type(index) is not int or index in self.finished_choices:
                    raise ValueError
                self.seen_choices.add(index)
                delta = choice.get("delta", {})
                if choice.get("finish_reason"):
                    self.finished_choices.add(index)
                    if any(delta.get(k) for k in ("content","reasoning_content","tool_calls")):
                        raise ValueError
                    continue
                if self.usage:
                    raise ValueError
                for field, name in (("reasoning_content", "reasoning"), ("content", "visible")):
                    value = delta.get(field)
                    if value is not None and not isinstance(value, str):
                        raise ValueError
                    if value:
                        emitted.add(name)
                calls = delta.get("tool_calls")
                if calls is not None and not isinstance(calls, list):
                    raise ValueError
                for call in calls or ():
                    if not isinstance(call, dict) or not isinstance(call.get("function", {}), dict):
                        raise ValueError
                    parts = [call.get("id"), *(call.get("function", {}).get(k) for k in ("name", "arguments"))]
                    if any(v is not None and not isinstance(v, str) for v in parts):
                        raise ValueError
                    if any(parts):
                        emitted.add("tool_updates")
        except (ValueError, UnicodeDecodeError):
            self.invalid("invalid_data")
            return None, False
        elapsed = stamp - self.row["request_received_ns"]
        if emitted and self.receipt["first_any_latency_ns"] is None:
            self.receipt["first_any_latency_ns"] = elapsed
        for name in emitted:
            channel = self.receipt["channels"][name]
            if channel["count"]:
                gap = stamp - self.last[name]
                channel["max_gap_ns"] = max(channel["max_gap_ns"] or 0, gap)
            else:
                channel["first_latency_ns"] = elapsed
            self.last[name] = stamp
            channel["count"] += 1
            channel["last_latency_ns"] = elapsed
        if "visible" in emitted and self.options.on_visible and self.receipt["issue"] is None:
            self.options.on_visible(self.row["turn"], self.receipt["channels"]["visible"]["count"], stamp)
        return packet, False

    def eof(self):
        if self.data or not (self.done and self.finished_choices and self.seen_choices == self.finished_choices and self.usage):
            self.invalid("incomplete_stream")
        self.receipt["complete"] = self.receipt["issue"] is None
