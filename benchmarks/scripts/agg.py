import re,sys
# aggregate prefill-timing fields over the chunks of the 196k prompt (the chunks between the 60k 'prefill tokens=' line and the 196k one)
f=sys.argv[1]; lines=open(f).read().splitlines()
ends=[i for i,l in enumerate(lines) if l.startswith('prefill tokens=')]
# the 196k prompt is the last 'prefill tokens=' line with tokens>190000
idx=[i for i in ends if int(re.search(r'tokens=(\d+)',lines[i]).group(1))>190000][-1]
prev=[i for i in ends if i<idx]; start=prev[-1] if prev else 0
tot={}; n=0
for l in lines[start:idx]:
    if not l.startswith('prefill-timing'): continue
    n+=1
    for k,v in re.findall(r'(\w+)=([-0-9.]+)',l):
        try: tot[k]=tot.get(k,0)+float(v)
        except: pass
print(f, lines[idx]); print('chunks',n)
keys=[k for k in tot if k.endswith('_ms') and tot[k]>5]
for k in sorted(keys,key=lambda k:-tot[k]): print(f"  {k:28s} {tot[k]/1000:8.2f} s")
