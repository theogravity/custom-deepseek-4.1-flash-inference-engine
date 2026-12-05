import sqlite3,collections,sys,bisect
db=sqlite3.connect(sys.argv[1]); R=sys.argv[2].split(',')
names=dict(db.execute("select id,value from StringIds"))
steps=max(c for (c,) in db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='gather_embed' group by deviceId"))
rt=db.execute("select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
main=collections.Counter(r[3] for r in rt).most_common(1)[0][0]
best={}
for r in rt:
    if r[3]!=main: continue
    if r[4] not in best or r[1]-r[0]>best[r[4]][1]-best[r[4]][0]: best[r[4]]=r
mr=sorted(best.values()); ms=[r[0] for r in mr]
nv=[(s,e,t) for s,e,t,g in db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59") if g==main]
for name in R:
    tot=0; api=collections.Counter(); n=collections.Counter(); k=0
    for s,e,t in nv:
        if t!=name: continue
        k+=1; tot+=e-s; i=bisect.bisect_left(ms,s)
        while i<len(mr) and mr[i][0]<e:
            nm=names[mr[i][2]].split('_v')[0]; api[nm]+=min(mr[i][1],e)-mr[i][0]; n[nm]+=1; i+=1
    print(f"== {name}: {tot/1e6/steps:.2f} ms/step ({k/steps:.1f}/step); API {sum(api.values())/1e6/steps:.2f}, host code {(tot-sum(api.values()))/1e6/steps:.2f}")
    for a,v in api.most_common(10): print(f"   {a:28} {v/1e6/steps:6.2f} ms/step {n[a]/steps:8.1f}/step")
