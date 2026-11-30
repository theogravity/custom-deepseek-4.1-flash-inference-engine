import json, re, statistics as st, sys, os
arms = sys.argv[1:] or ['n19b','vllm']
def edit(a,c):
    try:
        w=[json.loads(l) for l in open(f'/tmp/c46/{a}-c{c}.jsonl')]; m=[x for x in w if not x['warmup']]
        return f"{st.median(x['upstream_tok_s'] for x in m):.0f}"
    except Exception: return '—'
def dec(a):
    try:
        t=open(f'/tmp/c46/{a}-decode28k.txt').read()
        r={int(m.group(1)):m.group(2) for m in re.finditer(r'rep1 (\d) streams: .*?aggregate (\d+) tok/s', t)}
        return ' / '.join(r.get(k,'—') for k in (1,4,6))
    except Exception: return '—'
def ttft(a,f):
    try: return ' / '.join(f"{json.loads(l)['ttft_s']:.2f}" for l in open(f'/tmp/c46/{a}-{f}.jsonl'))
    except Exception: return '—'
def toks(a,f):
    try: return ' / '.join(f"{json.loads(l)['prompt_tokens']//1000}k" for l in open(f'/tmp/c46/{a}-{f}.jsonl'))
    except Exception: return '—'
def passed(a,f):
    try: return all(json.loads(l).get('passed') for l in open(f'/tmp/c46/{a}-{f}.jsonl'))
    except Exception: return None
def lp(a):
    out=[]
    for w in (5000,19000,62000,160000):
        try:
            t=open(f'/tmp/c46/{a}-lp-{w}.txt').read(); m=re.search(r'(\d+) prompt tokens in ([\d.]+)s = (\d+) tok/s; needle (\w+)', t)
            out.append(f"{m.group(2)} s ({m.group(3)} tok/s{'' if m.group(4)=='FOUND' else ', needle MISSING'})" if m else 'fail')
        except Exception: out.append('—')
    return ' / '.join(out)
def six(a):
    try:
        t=open(f'/tmp/c46/{a}-six400.txt').read()
        passes=re.findall(r'pass (\d).*?wall ([\d.]+)', t)
        if passes: return ' / '.join(f"p{p}: {w} s" for p,w in passes)
        return t.strip().splitlines()[-1][:80]
    except Exception: return '—'
rows=[('Code edit 25.6k, tok/s at 1 / 4 / 6 clients (6-wave medians)', lambda a: ' / '.join(edit(a,c) for c in (1,4,6))),
      ('Greedy agentic decode, 28k warm prefix, tok/s at 1 / 4 / 6 streams (pass 2)', dec),
      ('Agent-turn TTFT after a 6-client wave, 1k / 2k / 4k / 8k / 12k / 16k new tokens (s)', lambda a: ttft(a,'tails')),
      ('Prompt after decode, 32k / 64k / 128k / 196k tokens, TTFT (s)', lambda a: ttft(a,'long')),
      ('Cold prompt wall incl. answer, ~16k / 59k / 193k / 498k tokens (long_prefill.py)', lp),
      ('Cold TTFT probe, 16k / 60k / 196k / 505k tokens (s)', lambda a: ttft(a,'coldttft')),
      ('Six concurrent ~404k requests (six400.py)', six)]
print('| Benchmark | ' + ' | '.join(arms) + ' |'); print('|---|' + '---:|'*len(arms))
for name,f in rows: print(f'| {name} | ' + ' | '.join(f(a) for a in arms) + ' |')
for a in arms:
    try: print(a, 'state:', open(f'/tmp/c46/{a}-gpu.txt').read().strip())
    except Exception: pass
