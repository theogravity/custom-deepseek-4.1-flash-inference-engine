# compare_outputs.py <a.jsonl> <b.jsonl>: per-(wave, function) output hashes of two decode.sh runs (non-warm-up waves).
# Equal hashes = identical greedy outputs; use after any change that should not alter arithmetic.
import json,sys
def hashes(f):
    out={}
    for l in open(f):
        w=json.loads(l)
        if w.get('warmup'): continue
        for r in w['rows']: out[(w['wave'], r['start_function'])]=r['content_sha256'][:12]
    return out
a=hashes(sys.argv[1]); b=hashes(sys.argv[2])
same=sum(1 for k in a if b.get(k)==a[k]); both=sum(1 for k in a if k in b)
print(f"{sys.argv[1]} vs {sys.argv[2]}: identical {same}/{both} (wave,function) outputs")
for k in sorted(a):
    if k in b and b[k]!=a[k]: print('  differs', k, a[k], b[k])
