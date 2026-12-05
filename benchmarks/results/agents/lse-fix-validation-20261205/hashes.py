#!/usr/bin/env python3
"""Prime hashes vs the latest reference, plus coding-decode throughput per arm.
usage: hashes.py <results dir>"""
import glob, json, os, statistics, sys
REF = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
d = sys.argv[1]
def meta(label):
    m = {}
    for line in open(os.path.join(d, label + ".meta")):
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1); m[k] = v
    return m
for f in sorted(glob.glob(os.path.join(d, "*-coding404k.jsonl")), key=os.path.getmtime):
    label = os.path.basename(f)[: -len("-coding404k.jsonl")]
    try:
        r = json.loads(open(f).readline())
    except Exception as e:
        print(f"{label}: no prime result ({e})"); continue
    hs = [row["sha256"][:8] for row in r["rows"]]
    m = meta(label)
    line = (f"{label:5s} image={m.get('image','?').split(':')[-1]:32s} prime={r['seconds']:.1f}s valid={r['all_valid']} "
            f"hashes={' '.join(hs)} match_ref={hs == REF} xid={m.get('xid_before')}->{m.get('xid_after')} cores={m.get('cores_copied')} fatal={m.get('fatal_lines')}")
    dec = os.path.join(d, label + "-decode.jsonl")
    if os.path.exists(dec):
        rows = [json.loads(l) for l in open(dec) if l.startswith("{")]
        line += f" decode_rows={len(rows)}"
    print(line)
