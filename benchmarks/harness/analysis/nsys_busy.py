#!/usr/bin/env python3
"""GPU busy fractions from an nsys sqlite: each GPU alone, either GPU, and either GPU or a copy
engine. Large 'neither busy' time means the step is host- or latency-bound."""
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
def union(xs):
    xs = sorted(xs); tot = 0; cs, ce = xs[0]
    for s, e in xs[1:]:
        if s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    return tot + ce - cs, xs[-1][1] - xs[0][0]
devs = [r[0] for r in db.execute("select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL")]
ks = {d: [(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?", (d,))] for d in devs}
mc = [(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY")]
for d in devs:
    u, span = union(ks[d]); print(f"GPU {d} kernels busy {u / span:.3f}")
allk = [x for d in devs for x in ks[d]]
u, span = union(allk); print(f"either GPU busy {u / span:.3f}")
u, span = union(allk + mc); print(f"either GPU or a copy busy {u / span:.3f} (span {span / 1e9:.2f} s)")
