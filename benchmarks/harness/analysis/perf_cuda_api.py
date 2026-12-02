#!/usr/bin/env python3
"""usage: perf_cuda_api.py <perf script -F tid,ip,sym output>: share of the busiest thread's samples
per CUDA runtime call (first resolved native caller) or plain host code."""
import collections, re, sys
samples=[]; cur=None
for line in open(sys.argv[1]):
    if not line.startswith('\t') and line.strip():
        cur={'tid':line.split()[0],'f':[]}; samples.append(cur)
    elif line.strip() and cur is not None:
        p=line.strip().split(None,1); cur['f'].append(p[1] if len(p)>1 else '?')
main=collections.Counter(s['tid'] for s in samples).most_common(1)[0][0]
ms=[s for s in samples if s['tid']==main]
print('main samples',len(ms))
api=collections.Counter(); site=collections.Counter()
for s in ms:
    fs=s['f']; a=None; caller=None
    for i,f in enumerate(fs):
        if re.match(r'(cuda|cu)[A-Z]',f): a=f.split('(')[0]
        elif a and f not in ('[unknown]',) and not f.startswith('cu'):
            caller=re.sub(r'\(.*','',f).replace('(anonymous namespace)::',''); break
    if a is None:
        k=next((re.sub(r'::h[0-9a-f]{16}','',f) for f in fs if f!='[unknown]'),'?')
        api['(no cuda) '+k[:60]]+=1
    else:
        api[a]+=1; site[a+' <- '+(caller or '?')]+=1
for k,v in api.most_common(15): print(v,k)
print('---')
for k,v in site.most_common(25): print(v,k[:140])
