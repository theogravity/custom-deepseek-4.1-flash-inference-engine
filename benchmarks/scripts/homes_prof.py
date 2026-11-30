import sqlite3, collections, bisect, sys
db=sys.argv[1]
c=sqlite3.connect(db)
K={}; M={}
for dev in (0,1):
    K[dev]=c.execute("select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.deviceId=? order by k.start",(dev,)).fetchall()
    M[dev]=c.execute("select start,end,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? order by start",(dev,)).fetchall()
def intervals(dev):
    iv=sorted([(s,e) for s,e,_ in K[dev]]+[(s,e) for s,e,_ in M[dev]]); out=[]
    for s,e in iv:
        if out and s<=out[-1][1]: out[-1][1]=max(out[-1][1],e)
        else: out.append([s,e])
    return out
a=intervals(0); b=intervals(1)
t0=min(a[0][0],b[0][0]); t1=max(a[-1][1],b[-1][1]); span=t1-t0
ev=[]
for s,e in a: ev.append((s,1,0)); ev.append((e,-1,0))
for s,e in b: ev.append((s,1,1)); ev.append((e,-1,1))
ev.sort()
cnt=[0,0]; last=t0; tot=collections.Counter()
for t,d,dev in ev:
    tot[(cnt[0]>0,cnt[1]>0)]+=t-last; cnt[dev]+=d; last=t
print(f"span {span/1e6:.0f} ms; states:", {str(k):f"{v/span*100:.1f}%" for k,v in sorted(tot.items())})
nv=c.execute("select coalesce(s.value,n.text) nm, count(*), sum(n.end-n.start)/1e6 from NVTX_EVENTS n left join StringIds s on s.id=n.textId where n.end is not null group by nm order by 3 desc limit 12").fetchall()
print('NVTX host ranges:', ', '.join(f"{str(r[0])}:n{r[1]}:{r[2]:.0f}ms" for r in nv))
# attention ranges per second -> layers per second
att=[r for r in c.execute("select n.start,n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId where coalesce(s.value,n.text)='attention' and n.end is not null order by n.start")]
print('attention ranges', len(att), 'per 4s ->', f"{len(att)/(span/1e9):.0f}/s")
# timeline sample: 12 ms window in the middle, kernels on both devices with gaps
mid=t0+span//2
rows=[]
for dev in (0,1):
    for s,e,n in K[dev]:
        if s>=mid and s<mid+12_000_000: rows.append((s,e,n,dev))
    for s,e,bytes_ in M[dev]:
        if s>=mid and s<mid+12_000_000: rows.append((s,e,f"memcpy{bytes_//1024}KB",dev))
rows.sort()
prev={0:None,1:None}
for s,e,n,d in rows[:160]:
    gap=(s-prev[d])/1e3 if prev[d] else 0; prev[d]=max(prev[d] or 0,e)
    print(f"{(s-mid)/1e3:7.0f}us dev{d} {'gap%5.0f' % gap if gap>20 else '        '} {n[:30]:30s} {(e-s)/1e3:5.0f}us")
