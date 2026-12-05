import sqlite3,collections,sys
db=sqlite3.connect(sys.argv[1])
names=dict(db.execute("select id,value from StringIds"))
steps=max(c for (c,) in db.execute("select count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id where s.value='gather_embed' group by deviceId"))
rt=db.execute("select start,end,nameId,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
main=collections.Counter(r[3] for r in rt).most_common(1)[0][0]
nv=sorted((s,e,t) for s,e,t,g in db.execute("select start,end,coalesce(text,(select value from StringIds where id=textId)),globalTid from NVTX_EVENTS where end is not null and eventType=59") if g==main)
# stack sweep
ev=sorted((s,e,names[n]) for s,e,n,g in rt if g==main and names[n].rstrip('0123456789').rstrip('_v') in ('cudaFree','cudaMalloc','cudaMemGetInfo','cudaEventSynchronize','cudaMemcpy'))
cnt=collections.Counter(); tm=collections.Counter(); i=0; st=[]
for s,e,n in ev:
    while i<len(nv) and nv[i][0]<=s:
        while st and st[-1][1]<nv[i][0]: st.pop()
        st.append(nv[i]); i+=1
    while st and st[-1][1]<s: st.pop()
    k=(n.split('_v')[0],'/'.join(x[2] for x in st) or '(none)'); cnt[k]+=1; tm[k]+=e-s
for k,v in sorted(tm.items(),key=lambda x:-x[1])[:20]: print(f"{k[0]:22} {k[1]:35} {cnt[k]/steps:7.1f}/step {v/1e6/steps:6.2f} ms/step")
