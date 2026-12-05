#!/usr/bin/env python3
"""usage: nsys_drafter.py <sqlite>
Host-time attribution of the learned drafter (DSpark) inside decode steps, from an nsys capture
taken with DS4_NVTX=1 (CUDA + NVTX is enough; see profile-coding-404k-20261205).
A drafter window runs on the engine thread from the drafter's `gather_embed` launch (device 1, the
layer-39 device) to the end of its last device-to-host selection read-back, just before the target
pass's `gather_embed` (device 0). It is split at the first `markov_parts` launch into
  forward: noise embedding, three MTP stages (per-request attention + MoE), vocabulary head
  select:  per-request Markov chain, confidence head and read-backs (`draft.rs` / `confidence.rs`)
Reported per window: wall time, GPU busy per device (kernels + copies), drafter kernels by name,
CUDA API time and calls, NVTX sub-ranges (the drafter MoE has router_wait/routes/ep_groups), the
time the drafter's GPU (device 1) is idle split by phase, NVTX range and engine-thread activity,
and host time attributed to the kernel or copy it precedes (what the host was preparing)."""
import bisect, collections, sqlite3, sys

db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
names = dict(db.execute("select id,value from StringIds"))
rt = db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
main = collections.Counter(r[3] for r in rt).most_common(1)[0][0]
K = {c: (names[s], d, a, b) for c, s, d, a, b in db.execute(
    "select correlationId,shortName,deviceId,start,end from CUPTI_ACTIVITY_KIND_KERNEL")}
M = {c: (k, n, d, a, b) for c, k, n, d, a, b in db.execute(
    "select correlationId,copyKind,bytes,deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMCPY")}
ev = [(s, e, names[n].split("_v")[0], c) for s, e, n, g, c in rt if g == main]
evs = [r[0] for r in ev]
nv = sorted((s, e, t) for s, e, t, g in db.execute(
    "select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid "
    "from NVTX_EVENTS where end is not null and eventType=59") if g == main)
nvs = [x[0] for x in nv]

def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
U = {d: union([(a, b) for (_, dd, a, b) in K.values() if dd == d] +
              [(a, b) for (_, _, dd, a, b) in M.values() if dd == d]) for d in (0, 1)}
US = {d: [u[0] for u in U[d]] for d in U}

def busy(d, a, b):
    i, t = max(0, bisect.bisect_right(US[d], a) - 1), 0
    while i < len(U[d]) and U[d][i][0] < b:
        t += max(0, min(b, U[d][i][1]) - max(a, U[d][i][0])); i += 1
    return t

def idle_parts(d, a, b):
    i, t = max(0, bisect.bisect_right(US[d], a) - 1), a
    while t < b:
        while i < len(U[d]) and U[d][i][1] <= t:
            i += 1
        if i >= len(U[d]) or U[d][i][0] >= b:
            yield t, b; return
        if U[d][i][0] > t:
            yield t, U[d][i][0]
        t = max(t, U[d][i][1]); i += 1

def label(r):
    if r[3] in K: return f"K:{K[r[3]][0]}@{K[r[3]][1]}"
    if r[3] in M: return f"M:{M[r[3]][0]}:{M[r[3]][1]}B"
    return None

ge = [(i, K[c][1]) for i, (s, e, n, c) in enumerate(ev) if c in K and K[c][0] == "gather_embed"]
wins = []
for x, (i, d) in enumerate(ge):
    if d != 1 or x + 1 >= len(ge) or ge[x + 1][1] != 0:
        continue
    seg = ev[i:ge[x + 1][0]]
    fm = next((k for k, r in enumerate(seg) if r[3] in K and K[r[3]][0] == "markov_parts"), None)
    if fm is None:
        continue
    last = max(k for k, r in enumerate(seg) if r[3] in M and M[r[3]][0] == 2)
    wins.append((seg[0][0], seg[fm][0], seg[last][1], seg[:last + 1], fm))
n = len(wins)
print(f"drafter windows {n}")
tot = collections.Counter(); kern = collections.Counter(); kcnt = collections.Counter()
api = {p: collections.Counter() for p in ("forward", "select")}
calls = {p: collections.Counter() for p in ("forward", "select")}
rng = collections.Counter(); idle = collections.Counter(); prep = collections.Counter(); prepn = collections.Counter()
for a, f, b, seg, fm in wins:
    tot["window"] += b - a; tot["forward"] += f - a; tot["select"] += b - f
    for d in (0, 1):
        tot[f"busy d{d}"] += busy(d, a, b)
        tot[f"busy d{d} forward"] += busy(d, a, f); tot[f"busy d{d} select"] += busy(d, f, b)
    for s, e, nm, c in seg:
        p = "forward" if s < f else "select"
        api[p][nm] += e - s; calls[p][nm] += 1
        if c in K:
            kern[(K[c][0], K[c][1])] += K[c][3] - K[c][2]; kcnt[(K[c][0], K[c][1])] += 1
    for s, e, t in nv:
        if s >= a and e <= b:
            rng[t] += e - s
    for p0, q0 in idle_parts(1, a, b):
        phase = "select" if p0 >= f else "forward"
        k, r = bisect.bisect_right(nvs, p0) - 1, "-"
        while k >= 0 and nv[k][0] >= a:
            if nv[k][1] > p0:
                r = nv[k][2]; break
            k -= 1
        t, k = p0, bisect.bisect_right(evs, p0) - 1
        while t < q0:
            if 0 <= k < len(ev) and ev[k][0] <= t < ev[k][1]:
                e2 = min(q0, ev[k][1]); idle[(phase, r, ev[k][2])] += e2 - t
            else:
                nxt = ev[k + 1][0] if k + 1 < len(ev) else q0
                e2 = min(q0, max(nxt, t + 1)); idle[(phase, r, "(host code)")] += e2 - t
            t = e2; k += 1
    pend = 0
    for p0, q0 in zip(seg[:fm], seg[1:fm + 1]):
        pend += max(0, q0[0] - p0[1])
        lb = label(q0)
        if lb is None:
            pend += q0[1] - q0[0]; continue
        prep[lb] += pend; prepn[lb] += 1; pend = 0
ms = lambda v: v / 1e6 / n
print("per window (ms): " + ", ".join(f"{k} {ms(v):.3f}" for k, v in tot.items()))
print("drafter-window kernels (GPU ms, launches per window):")
for k, v in kern.most_common(16):
    print(f"   {k[0]:28} d{k[1]} {ms(v):7.3f} {kcnt[k] / n:7.1f}")
for p in ("forward", "select"):
    print(f"CUDA API in {p} (ms, calls per window):")
    for k, v in api[p].most_common(10):
        print(f"   {k:26} {ms(v):7.3f} {calls[p][k] / n:7.1f}")
print("NVTX ranges inside the window (ms):", ", ".join(f"{k} {ms(v):.3f}" for k, v in rng.most_common()))
it = collections.Counter()
for (p, r, _), v in idle.items():
    it[p] += v; it[(p, r)] += v
print("device 1 idle (ms): " + ", ".join(f"{k} {ms(v):.3f}" for k, v in sorted(it.items(), key=lambda z: str(z[0]))))
for k, v in idle.most_common(16):
    print(f"   {k[0]:8} {k[1]:12} {k[2]:26} {ms(v):.3f}")
print("forward: host time (gaps + non-launch API) before each kernel/copy (ms, count per window):")
for k, v in prep.most_common(14):
    print(f"   {k:36} {ms(v):7.3f} {prepn[k] / n:6.1f}")
