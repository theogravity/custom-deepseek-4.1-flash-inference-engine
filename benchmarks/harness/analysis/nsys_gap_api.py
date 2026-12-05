#!/usr/bin/env python3
"""Attribute GPU idle gaps (>20 us between kernels on a device) to what the engine thread did
meanwhile: the CUDA API calls between the two launches, plain host code, launch latency, or a
cross-device dependency (next kernel already launched). Then details synchronous memcpys inside gaps."""
import sqlite3, collections, sys, bisect
db=sqlite3.connect(sys.argv[1])
names=dict(db.execute("select id,value from StringIds"))
def dedupe(rows, corr=3):
    """nsys records backtraced calls (cudabacktrace) twice: an outer row (cudaFree, with the callchain)
    and the inner versioned row (cudaFree_v3020) with the same correlationId. Keep the outer one."""
    best = {}
    for r in rows:
        c = r[corr]
        if c not in best or (r[1] - r[0]) > (best[c][1] - best[c][0]): best[c] = r
    return list(best.values())
rt=dedupe(db.execute("select start,end,nameId,correlationId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall())
main=collections.Counter(r[4] for r in rt).most_common(1)[0][0]
rt=[r for r in rt if r[4]==main]; rt.sort()
launch_of={r[3]:r[0] for r in rt}
starts=[r[0] for r in rt]
tot=collections.Counter(); gaps_total=0; cpu_only=0
for dev in (0,1):
    ks=db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,)).fetchall()
    for (s0,e0,c0),(s1,e1,c1) in zip(ks,ks[1:]):
        g=s1-e0
        if g<20000: continue
        l1=launch_of.get(c1)
        if l1 is None: continue
        # host window: from e0 (gpu went idle) to launch of next kernel l1
        w0=e0; w1=min(l1,s1)
        if w1<=w0: tot['(launched early: device dependency)']+=g; gaps_total+=g; continue
        i=bisect.bisect_left(starts,w0)
        api=0
        while i<len(rt) and rt[i][0]<w1:
            a=min(rt[i][1],w1)-max(rt[i][0],w0)
            if a>0: tot[names[rt[i][2]].replace('_v3020','').replace('_v7000','')]+=a; api+=a
            i+=1
        tot['(host code, no CUDA call)']+=max(0,(w1-w0)-api)
        tot['(launch-to-start latency)']+=s1-w1
        gaps_total+=g
print('gap time both GPUs',gaps_total/1e9)
for k,v in tot.most_common(14): print(round(v/1e9,3),k)
# second pass: detail memcpy kinds and malloc sizes inside gaps
kind={r[0]:(r[1],r[2]) for r in db.execute("select correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY")}
det=collections.Counter(); cnt=collections.Counter()
rows=[r for r in rt]
for dev in (0,1):
    ks=db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,)).fetchall()
    for (s0,e0,c0),(s1,e1,c1) in zip(ks,ks[1:]):
        if s1-e0<20000: continue
        l1=launch_of.get(c1)
        if l1 is None or l1<=e0: continue
        i=bisect.bisect_left(starts,e0)
        while i<len(rt) and rt[i][0]<l1:
            n=names[rt[i][2]]
            if n in ('cudaMemcpy','cudaMemcpy_v3020'):
                k=kind.get(rt[i][3],('?','?'))
                key=f'memcpy kind {k[0]} bytes {k[1]}'
                det[key]+=rt[i][1]-rt[i][0]; cnt[key]+=1
            i+=1
for k,v in det.most_common(10): print(round(v/1e6,1),'ms',cnt[k],k)
