"""Sizing from DS4_ALLOC_TRACE=1 (pool misses = new cudaMalloc'd transients, top 15 call sites per 20 s
window, count and max capacity in f32 elements) plus DS4_STEP_TIMING=1 step windows (256 steps each).
Usage: python3 -I alloc_sizing.py <server.log> <utc-start> <utc-end>"""
import re, sys
from collections import defaultdict
from datetime import datetime
log, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
win = defaultdict(list); steps = []
for l in open(log, errors="replace"):
    t = l[:19]
    if not (t0 <= t <= t1):
        continue
    m = re.search(r"alloc trace: (\d+) allocs \(max (\d+) elements\) (.*)", l)
    if m:
        site = re.sub(r"engram::with_prefetched_engrams\S*.*", "engram::with_prefetched_engrams", m.group(3))
        site = re.sub(r"::<[^<>]*(<[^<>]*>)*[^<>]*>", "", site)
        win[l[:19]].append((int(m.group(1)), int(m.group(2)), site.strip()))
    elif "step-timing" in l:
        steps.append(datetime.fromisoformat(l[:19]))
rate = (256 * (len(steps) - 1)) / (steps[-1] - steps[0]).total_seconds()
print(f"step rate {rate:.2f} steps/s from {len(steps)} step-timing windows ({steps[0]:%T}-{steps[-1]:%T} UTC); 20 s trace window = {20 * rate:.0f} steps")
agg = defaultdict(lambda: [0, 0])
full = [k for k in sorted(win)][1:]  # drop the first window (prime tail / restore)
for k in full:
    tot = sum(n for n, _, _ in win[k]); byt = sum(n * mx * 4 for n, mx, _ in win[k])
    print(f"window ending {k}: top-15 allocs {tot} ({tot / (20 * rate):.0f}/step, {tot / (20 * rate) / 40:.1f}/layer), upper-bound bytes {byt / (20 * rate) / 2**20:.0f} MiB/step")
    for n, mx, s in win[k]:
        a = agg[s]; a[0] += n; a[1] = max(a[1], mx)
nw = len(full); spw = 20 * rate
print(f"\nper call site, mean over {nw} decode windows (per step = count / {spw:.0f}); size = max capacity seen")
print(f"{'allocs/step':>11} {'max MiB':>8} {'MiB/step(ub)':>12}  site")
tot_n = tot_b = 0
for s, (n, mx) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    ps = n / nw / spw; mib = mx * 4 / 2**20
    tot_n += ps; tot_b += ps * mib
    print(f"{ps:11.1f} {mib:8.2f} {ps * mib:12.1f}  {s}")
print(f"{tot_n:11.1f} {'':8} {tot_b:12.1f}  total (top-15 sites only)")
