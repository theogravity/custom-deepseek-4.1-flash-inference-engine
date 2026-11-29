# nvtx.py <sqlite>: GPU kernel-busy fraction per NVTX range name, per device, plus host time per range
import sqlite3, sys, collections, bisect
db=sqlite3.connect(sys.argv[1]); cur=db.cursor()
tabs=[r[0] for r in cur.execute("select name from sqlite_master where type='table'")]
if 'NVTX_EVENTS' not in tabs: print('no NVTX_EVENTS'); sys.exit()
rngs=cur.execute("select start,end,text from NVTX_EVENTS where end is not null and text is not null").fetchall()
kern={d:sorted(cur.execute(f"select start,end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId={d}").fetchall()) for d in (0,1)}
def busy(iv,s,e):
    # total kernel time within [s,e] (kernels may overlap -> union)
    i=bisect.bisect_left(iv,(s,0)); i=max(0,i-5); t=0; cur_e=s
    for ks,ke in iv[i:]:
        if ks>=e: break
        if ke<=s: continue
        a=max(ks,cur_e); b=min(ke,e)
        if b>a: t+=b-a; cur_e=b
    return t
agg=collections.defaultdict(lambda:[0,0,0,0])  # count, host ns, dev0 busy, dev1 busy
for s,e,txt in rngs:
    a=agg[txt]; a[0]+=1; a[1]+=e-s; a[2]+=busy(kern[0],s,e); a[3]+=busy(kern[1],s,e)
w0=min(s for s,_,_ in rngs); w1=max(e for _,e,_ in rngs)
print(f"window {(w1-w0)/1e6:.0f} ms")
for name,(n,h,b0,b1) in sorted(agg.items(), key=lambda x:-x[1][1]):
    print(f"{name:12s} n={n:5d} host {h/1e6:8.1f} ms  dev0 busy {100*b0/max(h,1):5.1f}%  dev1 busy {100*b1/max(h,1):5.1f}%")
