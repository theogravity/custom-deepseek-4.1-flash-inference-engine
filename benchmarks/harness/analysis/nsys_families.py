#!/usr/bin/env python3
"""usage: nsys_families.py <sqlite> [step_kernel]
Decode-step attribution from an nsys capture taken with DS4_NVTX=1 (profile.sh / nsys.yml):
  - window, per-GPU busy, one-GPU-alone / both / neither shares (kernels; copies listed apart)
  - GPU time per kernel family per device, as ms per decode step and share of the window
  - GPU time per NVTX phase at launch (attention / moe sub-ranges / outside), per device
  - host time inside NVTX ranges on the engine thread (ms per step)
  - H2D copies by size class (expert-miss uploads are the multi-MB ones), count and time per step
  - CUDA API totals on the engine thread (sync, allocator, memory queries)
Steps (target passes) are counted from one kernel that runs once per pass on each GPU (default
gather_embed; pass another name to override)."""
import bisect, collections, re, sqlite3, sys

db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))

FAMILIES = [  # (family, regex on short kernel name); first match wins
    ("experts: project (expert GEMV)", r"^project$"),
    ("experts: other MoE kernels", r"^(prepare_down|rotate_input|rotate_output|swiglu|scatter_sum|scatter_sum_h|reduce_rows|reduce_rows_h|finish|finish_peer|scatter_peer.*|zero_slots|write_descriptors|build_decode_descriptors|pd_.*|f32_to_half_kernel|slot_table_set)$"),
    ("router (route_topk)", r"^route_topk_kernel$"),
    ("shared expert", r"^shared_swiglu$"),
    ("dense: mx_project/mx_sum", r"^(mx_project|mx_sum|mx_retile|stable_dot)$"),
    ("dense: TP wire/pack", r"^(interleave|pack_bf16|unpack_bf16|unpack_cols|round_bf16|unpack|quantize_input|scatter_result.*|unpack_weight)$"),
    ("indexer: scoring", r"^(score_packed_keys|score_mma_keys|prepare_index_fp8|score_batched_mqa|score_keys)$"),
    ("indexer: top-k/select", r"^(select_tile|rank_blocks|rank_positions|sample_threshold|collect_above_threshold|merge_thresholds|finish_compact_top|index_bounds|index_ids|chronological_ids|materialize_rescue_ranks|stage_index_inputs)$"),
    ("attention: fast_* core", r"^fast_"),
    ("attention: flash/sparse MLA", r"^(flash_|attend$|sparse|.*mla)"),
    ("attention: q/kv prep, gathers, compressor", r"^(gather|window_rows|normalize_rows|rot_cast_q|cast_rot_out|transform_heads|pool_pair_rows|pack_compressor|store)$"),
    ("residual / hyper-connections", r"^(expand|expand_prepare|hc_proj_parts|hc_proj_sum|mix_update|broadcast|capture_features|gather_embed|prepare|add_in_place)$"),
    ("head / sampling / drafter", r"^(head_gemv|pack_head|finish_parts.*|markov_parts.*|score_parts|confidence)$"),
    ("engram", r"^apply$"),
    ("cub / sort / memset", r"(cub|Radix|Sort|memset|Memset|DeviceScan|Reduce)"),
]
fam_re = [(f, re.compile(p)) for f, p in FAMILIES]
def family(n):
    for f, r in fam_re:
        if r.search(n):
            return f
    return "other: " + n[:40]

K = db.execute("select start,end,deviceId,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
devs = sorted({k[2] for k in K})
w0 = min(k[0] for k in K); w1 = max(k[1] for k in K); span = w1 - w0
def dedupe(rows, corr=3):
    """nsys records backtraced calls (cudabacktrace) twice: an outer row (cudaFree, with the callchain)
    and the inner versioned row (cudaFree_v3020) with the same correlationId. Keep the outer one."""
    best = {}
    for r in rows:
        c = r[corr]
        if c not in best or (r[1] - r[0]) > (best[c][1] - best[c][0]): best[c] = r
    return list(best.values())
rt = dedupe(db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall())
main = collections.Counter(r[4] for r in rt).most_common(1)[0][0]
launch = {r[3]: (r[0], r[4]) for r in rt}

# --- steps
cnt = collections.Counter(names[k[3]] for k in K)
cnt_dev = collections.Counter((names[k[3]], k[2]) for k in K)
# gather_embed runs once per target pass on each GPU (the token embedding of the verification rows);
# the step count is its count on one device. Cross-check: route_topk_kernel / 40 MoE layers.
step_k = sys.argv[2] if len(sys.argv) > 2 else "gather_embed"
steps = max([cnt_dev[(step_k, d)] for d in {k[2] for k in K}] + [1])
print(f"window {span/1e9:.3f} s; devices {devs}; step kernel '{step_k}' x{steps} -> {span/1e6/max(steps,1):.1f} ms per step")
print(f"cross-check: route_topk_kernel/40 = {cnt['route_topk_kernel']/40:.1f}, engram apply/2 = {cnt['apply']/2:.1f} passes")

# --- busy / overlap
def union(xs):
    xs = sorted(xs); out = []
    for s, e in xs:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
iv = {d: union([(k[0], k[1]) for k in K if k[2] == d]) for d in devs}
mc = db.execute("select start,end,deviceId,copyKind,bytes,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
def total(u): return sum(e - s for s, e in u)
def intersect(a, b):
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if s < e: out.append([s, e])
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return out
print("\n== busy (kernels), share of window")
for d in devs: print(f"GPU {d} busy {total(iv[d])/span:.3f}  launches {sum(1 for k in K if k[2]==d)} ({sum(1 for k in K if k[2]==d)/max(steps,1):.0f} per step)")
if len(devs) == 2:
    a, b = iv[devs[0]], iv[devs[1]]
    both = total(intersect(a, b)); ea = total(a) - both; eb = total(b) - both
    either = total(union(a + b)); cp = union([(m[0], m[1]) for m in mc])
    print(f"both {both/span:.3f}  GPU {devs[0]} alone {ea/span:.3f}  GPU {devs[1]} alone {eb/span:.3f}  one-GPU-alone {(ea+eb)/span:.3f}  neither {1-either/span:.3f}  neither (counting copies) {1-total(union(a+b+cp))/span:.3f}")
    print(f"per step ms: both {both/1e6/steps:.1f}  {devs[0]} alone {ea/1e6/steps:.1f}  {devs[1]} alone {eb/1e6/steps:.1f}  neither {(span-either)/1e6/steps:.1f}")

# --- families
print("\n== GPU time by kernel family: ms per step (share of window) per device, launches per step")
fam = collections.defaultdict(lambda: collections.Counter()); fl = collections.defaultdict(collections.Counter)
for s, e, d, n, c in K:
    f = family(names[n]); fam[f][d] += e - s; fl[f][d] += 1
rows = sorted(fam.items(), key=lambda x: -sum(x[1].values()))
print(f"{'family':45} " + "  ".join(f"{'GPU'+str(d)+' ms':>10} {'share':>6} {'n/step':>6}" for d in devs) + f"  {'sum ms':>7}")
for f, c in rows:
    print(f"{f:45} " + "  ".join(f"{c[d]/1e6/steps:10.2f} {c[d]/span:6.3f} {fl[f][d]/steps:6.0f}" for d in devs) + f"  {sum(c.values())/1e6/steps:7.2f}")
print("top kernels (GPU ms per step, all devices):")
kt = collections.Counter(); kn = collections.Counter()
for s, e, d, n, c in K: kt[(names[n], d)] += e - s; kn[(names[n], d)] += 1
for (n, d), t in kt.most_common(25):
    print(f"   GPU{d} {n[:40]:40} {t/1e6/steps:7.2f} ms  {kn[(n,d)]/steps:6.1f}/step  avg {t/kn[(n,d)]/1e3:7.1f} us")

# --- NVTX
try:
    nv = db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59").fetchall()
except sqlite3.OperationalError:
    nv = []
if nv:
    by_t = collections.defaultdict(list)
    for s, e, t, g in nv: by_t[g].append((s, e, t))
    for g in by_t: by_t[g].sort()
    # innermost range path at each launch
    kl = sorted(((launch[c][0], launch[c][1], i) for i, (s, e, d, n, c) in enumerate(K) if c in launch))
    path = {}
    ptr = collections.Counter(); stacks = collections.defaultdict(list)
    for t, g, i in kl:
        rs = by_t.get(g, []); st = stacks[g]
        while ptr[g] < len(rs) and rs[ptr[g]][0] <= t:
            while st and st[-1][1] < rs[ptr[g]][0]: st.pop()
            st.append(rs[ptr[g]]); ptr[g] += 1
        while st and st[-1][1] < t: st.pop()
        path[i] = "/".join(r[2] for r in st) or "(no range)"
    print("\n== GPU time by NVTX range at launch (ms per step per device)")
    pt = collections.defaultdict(collections.Counter)
    for i, (s, e, d, n, c) in enumerate(K): pt[path.get(i, "(no launch)")][d] += e - s
    for p, c in sorted(pt.items(), key=lambda x: -sum(x[1].values()))[:25]:
        print(f"   {p[:60]:60} " + "  ".join(f"GPU{d} {c[d]/1e6/steps:7.2f}" for d in devs))
    print("\n== host time in NVTX ranges on the engine thread (ms per step, count per step)")
    ht = collections.Counter(); hn = collections.Counter()
    for s, e, t, g in nv:
        if g == main: ht[t] += e - s; hn[t] += 1
    for t, v in ht.most_common(): print(f"   {t:20} {v/1e6/steps:8.2f} ms  {hn[t]/steps:6.1f}/step  avg {v/hn[t]/1e3:7.1f} us")

# --- copies
print("\n== copies (ms per step, count per step)")
kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
cc = collections.Counter(); ct = collections.Counter()
for s, e, d, k, b, c in mc:
    cls = "<64KB" if b < 65536 else "<1MB" if b < 1 << 20 else "<8MB" if b < 8 << 20 else ">=8MB"
    key = (kinds.get(k, str(k)), cls, d); cc[key] += 1; ct[key] += e - s
for key, v in sorted(ct.items(), key=lambda x: -x[1]):
    print(f"   {key[0]:4} {key[1]:6} GPU{key[2]}  {cc[key]/steps:7.2f}/step  {v/1e6/steps:7.3f} ms/step  avg {v/cc[key]/1e3:8.1f} us  total {cc[key]}")

# --- API on the engine thread
print("\n== CUDA API on the engine thread (ms per step, calls per step)")
at = collections.Counter(); an = collections.Counter()
for s, e, n, c, g in rt:
    if g == main: at[names[n]] += e - s; an[names[n]] += 1
for n, v in at.most_common(14): print(f"   {n[:40]:40} {v/1e6/steps:8.2f} ms  {an[n]/steps:7.1f}/step  avg {v/an[n]/1e3:7.1f} us")

# --- both GPUs idle: what the engine thread was doing (the step's critical path when nothing runs)
if len(devs) == 2:
    busy = union([(k[0], k[1]) for k in K])
    idle = [(busy[i][1], busy[i + 1][0]) for i in range(len(busy) - 1) if busy[i + 1][0] > busy[i][1]]
    starts_sorted = sorted((k[0], launch.get(k[4], (None,))[0]) for k in K)
    kst = [x[0] for x in starts_sorted]
    mrt = sorted(r for r in rt if r[4] == main); mst = [r[0] for r in mrt]
    cpi = union([(m[0], m[1]) for m in mc]); cps = [c[0] for c in cpi]
    bd = collections.Counter(); tot_idle = 0
    for a, b in idle:
        g = b - a; tot_idle += g
        j = bisect.bisect_left(kst, b); l = starts_sorted[j][1] if j < len(kst) else None
        if l is None: bd["(unknown)"] += g; continue
        if l <= a:  # next kernel already launched: waiting on a copy/event dependency or launch latency
            # copy busy inside the window?
            cb = 0; i = max(0, bisect.bisect_right(cps, a) - 1)
            while i < len(cpi) and cpi[i][0] < b:
                cb += max(0, min(cpi[i][1], b) - max(cpi[i][0], a)); i += 1
            bd["launched: copy engine busy"] += cb; bd["launched: waiting (event dep / latency)"] += g - cb; continue
        h1 = min(l, b); i = max(0, bisect.bisect_left(mst, a) - 1); api = 0
        while i < len(mrt) and mrt[i][0] < h1:
            o = min(mrt[i][1], h1) - max(mrt[i][0], a)
            if o > 0: bd["api: " + names[mrt[i][2]].replace("_v3020", "").replace("_v7000", "")] += o; api += o
            i += 1
        bd["host code (no CUDA call)"] += max(0, (h1 - a) - api); bd["launch-to-start latency"] += b - h1
    print(f"\n== both GPUs idle: {tot_idle/1e6/steps:.1f} ms per step ({tot_idle/span:.3f} of window), engine-thread activity")
    for k2, v in bd.most_common(16): print(f"   {k2:45} {v/1e6/steps:7.2f} ms/step  {v/tot_idle:6.3f}")

# --- per-layer phase windows: GPU span of the kernels launched inside each top-level NVTX range
# ("attention" or "moe") on the engine thread; between-phase time (residual, head, drafter, host) is
# the rest of the window. Spans of consecutive phases do not overlap in this engine (one host thread).
if nv:
    tops = sorted((s, e, t) for s, e, t, g in nv if g == main and t in ("attention", "moe"))
    tst = [x[0] for x in tops]
    span_of = {}
    for i, (s, e, d, n, c) in enumerate(K):
        if c not in launch or launch[c][1] != main: continue
        t = launch[c][0]; j = bisect.bisect_right(tst, t) - 1
        if j >= 0 and tops[j][1] >= t:
            a = span_of.get(j)
            span_of[j] = (min(a[0], s), max(a[1], e), a[2] | {d}) if a else (s, e, {d})
    ph = collections.Counter(); one = collections.Counter(); nph = collections.Counter()
    covered = []
    for j, (a, b, ds) in span_of.items():
        t = tops[j][2]; ph[t] += b - a; nph[t] += 1; covered.append((a, b))
        busy_d = {d: total(intersect(iv[d], [[a, b]])) for d in devs}
        one[t] += sum(busy_d.values())
    cov = total(union(covered))
    print("\n== per-layer phase windows (GPU span from first kernel start to last kernel end of the range)")
    for t in ("attention", "moe"):
        if nph[t]:
            print(f"   {t:10} {ph[t]/1e6/steps:7.2f} ms/step wall  ({nph[t]/steps:.1f} per step, avg {ph[t]/nph[t]/1e3:.0f} us); "
                  f"GPU-busy inside, both devices summed {one[t]/1e6/steps:.2f} ms/step")
    print(f"   outside both phases (residual, head, drafter, sampling, host between phases) {(span - cov)/1e6/steps:7.2f} ms/step")
