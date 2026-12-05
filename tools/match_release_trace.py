#!/usr/bin/env python3
"""Match GPU fault addresses against a native release trace.

The engine prints its allocation/release ring (``release-trace ...`` lines, see
``native/release_trace.cuh``) when a fatal CUDA error stops the worker. Give this
tool the server log and the fault address(es) from the kernel's Xid line:

  tools/match_release_trace.py server.log 0x78933d26b000

For each address it lists, in order, every traced allocation or release whose
range contained the address and whether the range was still live at the dump.
"""
import argparse
import datetime
import re

LINE = re.compile(r"release-trace seq=(\d+) t=(\d+) dev=(-?\d+) kind=(\w+) ptr=(0x[0-9a-f]+|\(nil\)) end=(0x[0-9a-f]+|\(nil\)) "
                  r"bytes=(\d+) stream=(\S+) rc=(-?\d+) a0=(\d+) a1=(\d+) at=(\S+)")
LIVE = re.compile(r"release-trace live ptr=(0x[0-9a-f]+) end=(0x[0-9a-f]+) bytes=(\d+)")
MAP = re.compile(r"release-trace map ([0-9a-f]+)-([0-9a-f]+) (\S+) (\S+) (\S+) (\S+)\s*(.*)")


def parse_addr(text):
    return int(text.replace("_", ""), 16)


def stamp(ns):
    return datetime.datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S.%f")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("addresses", nargs="+", help="fault addresses from the Xid line, e.g. 0x7893_3d26b000")
    ap.add_argument("--window", type=int, default=0, help="also print the N entries recorded just before the dump")
    args = ap.parse_args()
    entries, live, maps, header = [], [], [], None
    for line in open(args.log, errors="replace"):
        if line.startswith("release-trace dump:"):
            header = line.strip()
        m = LINE.search(line)
        if m:
            seq, t, dev, kind, ptr, end, nbytes, stream, rc, a0, a1, at = m.groups()
            ptr_i = 0 if ptr == "(nil)" else int(ptr, 16)
            end_i = 0 if end == "(nil)" else int(end, 16)
            entries.append(dict(seq=int(seq), t=int(t), dev=int(dev), kind=kind, ptr=ptr_i, end=end_i,
                                bytes=int(nbytes), stream=stream, rc=int(rc), a0=int(a0), a1=int(a1), at=at))
            continue
        m = LIVE.search(line)
        if m:
            live.append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))))
            continue
        m = MAP.search(line)
        if m:
            maps.append((int(m.group(1), 16), int(m.group(2), 16), m.group(3), m.group(7).strip()))
    print(header or "no release-trace dump found")
    print(f"{len(entries)} entries, {len(live)} live ranges, {len(maps)} process mappings at the dump")
    for text in args.addresses:
        addr = parse_addr(text)
        print(f"\n== {text}")
        hits = [e for e in entries if e["ptr"] and e["ptr"] <= addr < e["end"]]
        for e in hits:
            print(f"  seq={e['seq']} {stamp(e['t'])} dev={e['dev']} {e['kind']:<12} ptr={e['ptr']:#x} bytes={e['bytes']} "
                  f"offset={addr - e['ptr']} stream={e['stream']} rc={e['rc']} at={e['at']}")
        if not hits:
            print("  no traced allocation or release covered this address")
        owners = [r for r in live if r[0] <= addr < r[1]]
        print(f"  live at dump: {[f'{p:#x}+{n}' for p, _, n in owners] or 'none'}")
        inside = [m for m in maps if m[0] <= addr < m[1]]
        if inside:
            for start, end, perms, path in inside:
                print(f"  process mapping at dump: {start:#x}-{end:#x} {perms} {path or '(anonymous)'}")
        elif maps:
            below = max((m for m in maps if m[1] <= addr), key=lambda m: m[1], default=None)
            above = min((m for m in maps if m[0] > addr), key=lambda m: m[0], default=None)
            print("  not inside any process mapping at the dump;"
                  f" nearest below {below[0]:#x}-{below[1]:#x} {below[3] or '(anonymous)'}" if below else "  no mapping below",
                  f"; nearest above {above[0]:#x}-{above[1]:#x} {above[3] or '(anonymous)'}" if above else "")
    if args.window and entries:
        print(f"\n== last {args.window} entries before the dump")
        for e in entries[-args.window:]:
            print(f"  seq={e['seq']} {stamp(e['t'])} dev={e['dev']} {e['kind']:<12} ptr={e['ptr']:#x} bytes={e['bytes']} "
                  f"stream={e['stream']} rc={e['rc']} a0={e['a0']} a1={e['a1']} at={e['at']}")


if __name__ == "__main__":
    main()
