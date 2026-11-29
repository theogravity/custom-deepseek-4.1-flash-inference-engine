import sqlite3,sys
db=sqlite3.connect(sys.argv[1])
k=db.execute("select deviceId,start,end,(select value from StringIds where id=shortName) from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
m=db.execute("select deviceId,start,end,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY").fetchall()
t0=min(x[1] for x in k); t1=max(x[2] for x in k)
# central 90%
span=t1-t0; a=t0+span*0.05; b=t1-span*0.05
devs=sorted({x[0] for x in k})
import collections
ev=[]
for d,s,e,_ in k:
    s=max(s,a); e=min(e,b)
    if e>s: ev.append((s,1,d)); ev.append((e,-1,d))
ev.sort()
cnt=collections.Counter(); last=a; acc=collections.Counter()
for t,delta,d in ev:
    state=tuple(cnt[x]>0 for x in devs)
    acc[state]+=t-last; last=t; cnt[d]+=delta
acc[tuple(cnt[x]>0 for x in devs)]+=b-last
tot=b-a
for s,v in sorted(acc.items()): print(s, f"{100*v/tot:.1f}%")
for d in devs:
    busy=sum(min(e,b)-max(s,a) for dd,s,e,_ in k if dd==d and min(e,b)>max(s,a))
    print("dev",d,"kernel-busy(sum, may overlap)",f"{100*busy/tot:.1f}%", "kernels", sum(1 for x in k if x[0]==d))
print("window ms",tot/1e6)
mk=collections.Counter()
for d,s,e,kind,by in m: mk[(d,kind)]+=by
print(mk)
