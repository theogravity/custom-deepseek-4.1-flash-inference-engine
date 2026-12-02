#!/usr/bin/env python3
"""For GPU idle gaps whose next kernel was already launched (dependency waits): which activity on
the other GPU or a copy engine ended just before the kernel started (label includes copy bytes)."""
import sqlite3, collections, sys, bisect
db=sqlite3.connect(sys.argv[1])
names=dict(db.execute("select id,value from StringIds"))
rt=db.execute("select start,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
launch_of={c:s for s,c in rt}
acts=[]  # (end, label, dev)
for dev in (0,1):
    for s,e,n in db.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?",(dev,)):
        acts.append((e,'K'+str(dev)+':'+names[n][:28],dev))
kinds={1:'H2D',2:'D2H',8:'D2D',10:'P2P'}
for s,e,k,dev,b in db.execute("select start,end,copyKind,deviceId,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
    acts.append((e,f'C{dev}:{kinds.get(k,k)}:{b}',dev))
acts.sort(); ends=[a[0] for a in acts]
res=collections.Counter(); pairs=collections.Counter(); total=0
for dev in (0,1):
    ks=db.execute("select start,end,correlationId,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,)).fetchall()
    for (s0,e0,c0,n0),(s1,e1,c1,n1) in zip(ks,ks[1:]):
        g=s1-e0
        if g<20000: continue
        l=launch_of.get(c1)
        if l is None or l>e0: continue
        # dependency: find activity ending in (s1-15us, s1] other than the previous kernel on this device
        i=bisect.bisect_right(ends,s1)-1; who='?'
        while i>=0 and ends[i]>s1-15000:
            if not (acts[i][2]==dev and acts[i][1].startswith('K')):
                who=acts[i][1]; break
            i-=1
        res[who]+=g; pairs[f'dev{dev} {names[n0][:22]} -> {names[n1][:22]} after {who}']+=g; total+=g
print('dependency gap total', total/1e9)
for k,v in res.most_common(10): print(round(v/1e6),'ms',k)
print('--')
for k,v in pairs.most_common(15): print(round(v/1e6),'ms',k)
