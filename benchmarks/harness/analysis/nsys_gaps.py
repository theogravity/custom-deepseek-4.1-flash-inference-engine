#!/usr/bin/env python3
"""usage: nsys_gaps.py <sqlite> [top]: CUDA API totals, GPU busy per device and the largest idle
gaps by (previous kernel -> next kernel) transition."""
import sqlite3, collections, sys
db=sqlite3.connect(sys.argv[1])
names=dict(db.execute("select id,value from StringIds"))
for nm in ('cudaMemGetInfo_v3020','cudaMalloc_v3020','cudaFree_v3020','cudaEventSynchronize_v3020','cudaLaunchKernel_v7000'):
    r=db.execute("select count(*),sum(end-start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where s.value=?",(nm,)).fetchone()
    print(nm, r[0], (r[1] or 0)/1e9)
print('route_topk', db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='route_topk_kernel'").fetchone())
for dev in (0,1):
    ks=db.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? order by start",(dev,)).fetchall()
    prevn=collections.Counter(); tot=0; busy=sum(e-s for s,e,_ in ks)
    for (s0,e0,n0),(s1,e1,n1) in zip(ks,ks[1:]):
        g=s1-e0
        if g>20000:
            prevn[names[n0][:30]+' -> '+names[n1][:30]]+=g; tot+=g
    span=ks[-1][1]-ks[0][0]
    print('dev',dev,'busy',round(busy/span,3),'gaps>20us',round(tot/1e9,2),'of',round(span/1e9,2))
    for k,v in prevn.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 8): print('  ',round(v/1e6,1),'ms',k)
