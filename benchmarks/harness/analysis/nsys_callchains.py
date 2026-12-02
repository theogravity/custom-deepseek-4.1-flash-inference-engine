#!/usr/bin/env python3
"""usage: nsys_callchains.py <sqlite> <api,api,...>: total time per CUDA API call grouped by the
native frames of its backtrace (needs --cudabacktrace in the capture, see nsys.yml)."""
import sqlite3, collections, re, sys
db=sqlite3.connect(sys.argv[1])
names=dict(db.execute("select id,value from StringIds"))
cols=[r[1] for r in db.execute("pragma table_info(CUDA_CALLCHAINS)")]
chains=collections.defaultdict(list)
for row in db.execute("select id,symbol,stackDepth from CUDA_CALLCHAINS order by id,stackDepth"):
    chains[row[0]].append(names.get(row[1],'?'))
def short(fs):
    out=[]
    for f in fs:
        if 'ds4_flash_rs::' in f or f.startswith('ds_') or f.startswith('ds4_'):
            f=re.sub(r'::h[0-9a-f]{16}','',f).replace('ds4_flash_rs::','')
            f=re.sub(r'<[^<>]*>','',f)
            out.append(f[:50])
        if len(out)>=4: break
    return ' < '.join(out)
for api in sys.argv[2].split(','):
    c=collections.Counter(); t=collections.Counter()
    for s,e,cid in db.execute("select r.start,r.end,r.callchainId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds n on r.nameId=n.id where n.value=? and r.callchainId is not null",(api,)):
        k=short(chains.get(cid,[])); c[k]+=1; t[k]+=e-s
    print('==',api,sum(c.values()), round(sum(t.values())/1e9,3),'s')
    for k,v in t.most_common(10): print('  ',c[k],round(v/1e6,1),'ms',k)
