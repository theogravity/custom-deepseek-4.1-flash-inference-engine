"""Check scratch lifetime from a host trace. All allocation/use identifiers are symbolic."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile


class Violation(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Violation(reason)


def validate(lines):
    # Tokens stand for submitted work. Only an explicit synchronization completes
    # outstanding work on the host. A stream wait captures the event's current value.
    streams = {0: set(), 1: set()}
    stream_devices = {0: 0, 1: 1}
    events = {}
    completed = set()
    uses = {}
    published = set()
    allocation_tokens = {}
    freed = set()
    freed_count = 0
    reused_count = 0
    for token, line in enumerate(lines):
        op, device, obj, other = line.split()
        device, obj, other = map(int, (device, obj, other))
        if op == "stream":
            require(obj not in streams, "duplicate stream")
            streams[obj] = set()
            stream_devices[obj] = device
        if op in {"alloc", "use", "wait", "record", "free", "sync", "destroy"}:
            require(stream_devices.get(obj) == device, "invalid stream owner")
        if op == "alloc":
            require(other not in allocation_tokens, "duplicate allocation")
            allocation_tokens[other] = (token, device)
            streams[obj].add(token)
            uses[other] = set()
        elif op == "publish":
            require(allocation_tokens[obj][0] in completed, "published pending allocation")
            require(obj not in published, "duplicate publication")
            published.add(obj)
        elif op == "use":
            require(other in published - freed, "use outside allocation lifetime")
            uses[other].add(token)
            streams[obj].add(token)
        elif op == "event":
            require(obj not in events, "duplicate event")
            events[obj] = (device, set())
        elif op == "record":
            require(events[other][0] == device, "event recorded on wrong device")
            events[other] = (device, streams[obj].copy())
        elif op == "wait":
            streams[obj].update(events[other][1])
        elif op == "sync":
            completed.update(streams[obj])
        elif op == "complete":
            completed.update(events[obj][1])
        elif op == "event_destroy":
            del events[obj]
        elif op == "destroy":
            require(streams[obj] <= completed, "unregistered unfinished stream")
            del streams[obj], stream_devices[obj]
        elif op == "free":
            require(other in published - freed and allocation_tokens[other][1] == device,
                    "invalid retirement")
            require(uses[other] <= streams[obj] | completed, "retirement misses an outstanding use")
            freed.add(other)
            freed_count += 1
        elif op == "reuse":
            require(obj in published - freed and uses[obj] <= completed, "reuse before its readers completed")
            uses[obj].clear()
            reused_count += 1
        elif op == "completion_not_required":
            require(bool(uses[obj] - completed), "early fence completed work from a later generation")
        elif op != "stream":
            raise ValueError("unknown operation " + op)
    require(bool(freed) and freed == set(allocation_tokens), "incomplete lifetime trace")
    return {"events": len(lines), "frees": freed_count, "reuses": reused_count}


def run(executable):
    cases = []
    for scenario, owner in itertools.product(("normal", "cancel", "generations"), (0, 1)):
        data = subprocess.check_output([str(executable), scenario, str(owner)],
                                      env=dict(os.environ, DS4_ASYNC_TRANSIENTS="1"), text=True)
        lines = data.splitlines()
        cases.append(dict(scenario=scenario, owner=owner, **validate(lines)))
        if scenario in {"normal", "generations"}:
            # Edit an abstract dependency only after the complete valid native trace was collected.
            if scenario == "normal":
                reader_device = 1 - owner
                label = "missing_peer_wait_detected"
            else:
                reader_device = owner
                label = "missing_new_generation_wait_detected"
            last_use = max(i for i, line in enumerate(lines) if line.startswith(f"use {reader_device} "))
            stream = int(lines[last_use].split()[2])
            record = next(i for i in range(last_use + 1, len(lines))
                          if lines[i].startswith(f"record {reader_device} {stream} "))
            event = lines[record].split()[3]
            cut = next(i for i in range(record + 1, len(lines))
                       if lines[i].split()[0] == "wait" and lines[i].split()[3] == event)
            try:
                validate(lines[:cut] + lines[cut + 1:])
            except Violation as err:
                require(str(err) == "retirement misses an outstanding use", "unexpected negative-control verdict")
                cases[-1][label] = True
            else:
                raise ValueError("negative control passed")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-executable", type=Path, help="Use an already compiled trace helper")
    args = parser.parse_args()
    if args.trace_executable:
        cases = run(args.trace_executable.resolve())
    else:
        source = Path(__file__).resolve().with_name("trace.cpp")
        native = source.parents[2] / "native"
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "trace"
            subprocess.run([
                "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                "-I", str(native), str(source), "-o", str(executable),
            ], check=True)
            cases = run(executable)
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
