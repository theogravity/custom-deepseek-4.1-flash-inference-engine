import json,sys,statistics as st
for f in sys.argv[1:]:
    w=[json.loads(l) for l in open(f)]; m=[x for x in w if not x["warmup"]]
    u=st.median(x["upstream_tok_s"] for x in m); ww=st.median(x["whole_wave_tok_s"] for x in m)
    h=sorted({(r["start_function"],r["content_sha256"][:8]) for x in m for r in x["rows"]})
    print(f"{f.split('/')[-1]:40s} n={len(m)} upstream={u:6.1f} whole={ww:6.1f} waves={[round(x['upstream_tok_s']) for x in m]} hashes={len(h)}")
