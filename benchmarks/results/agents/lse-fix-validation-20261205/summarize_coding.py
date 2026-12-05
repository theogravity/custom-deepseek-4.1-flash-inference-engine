"""Summarise the 2026-12-05 second-attempt arms: coding waves, essay waves, prime seconds,
VRAM minima, native speculative acceptance (server log) and vLLM counters. Usage: python3 -I summarize.py <dir> <label>..."""
import json, re, sys
from pathlib import Path
from statistics import median

d = Path(sys.argv[1])
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def vram_min(label):
    p = d / f"{label}.vram"
    m = {}
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        for idx, free in re.findall(r"(\d+), (\d+)", line):
            m[idx] = min(m.get(idx, 1 << 30), int(free))
    return m
def spec(label):
    p = d / f"{label}.server.log"
    if not p.exists():
        return None
    out = {}
    for src, r, pr, ac in re.findall(r"speculative source=(\w+) rounds=(\d+) proposed=(\d+) accepted=(\d+)", p.read_text()):
        s = out.setdefault(src, [0, 0, 0])
        s[0] += int(r); s[1] += int(pr); s[2] += int(ac)
    return {k: dict(rounds=v[0], proposed=v[1], accepted=v[2], accepted_per_round=round(v[2] / v[0], 2) if v[0] else None,
                    acceptance=round(v[2] / v[1], 3) if v[1] else None) for k, v in out.items()}
for label in sys.argv[2:]:
    print(f"== {label}")
    prime = lines(d / f"{label}.prime.jsonl")
    if prime:
        print("  prime_s", round(prime[0]["seconds"], 1))
    recs = lines(d / f"{label}.jsonl")
    for r in recs:
        if "wave" in r and "aggregate_decode_tok_s" in r:
            extra = ""
            if "dspark" in r:
                ds = r["dspark"]; pf = r.get("prefix") or {}
                extra = (f" dspark/draft={ds['accepted_per_draft'] and round(ds['accepted_per_draft'],2)} rate={ds['acceptance_rate'] and round(ds['acceptance_rate'],3)}"
                         f" preempt={r.get('preemptions')} src={pf.get('prompt_tokens_by_source')}")
            elif r.get("delta"):
                extra = f" reused={r['delta'].get('prefix_reused_tokens')}"
            print(f"  coding wave {r['wave']}{' (warm-up)' if r['warmup'] else ''}: {r['aggregate_decode_tok_s']:.1f} upstream / {r['wall_tok_s']:.1f} wall, {r['seconds']:.1f} s, hashes {[x['sha256'][:8] for x in r['rows']]}{extra}")
        elif r.get("kind") == "prime":
            print("  essay prime_s", round(r["seconds"], 1))
        elif r.get("kind") == "wave":
            print(f"  essay wave {r['wave']}: {r['aggregate_tok_s']} tok/s, {r['seconds']:.1f} s, tokens {r['completion_tokens']}, ttft {r['ttft_s']}")
        elif "median_decode_tok_s" in r:
            print(f"  coding median {r['median_decode_tok_s']:.1f} upstream / {r['median_wall_tok_s']:.1f} wall over {r['measured_waves']} waves")
    essay = [r["aggregate_tok_s"] for r in recs if r.get("kind") == "wave" and r.get("aggregate_tok_s")]
    if essay:
        print(f"  essay median {median(essay):.1f}")
    print("  vram_min_free_MiB", vram_min(label))
    s = spec(label)
    if s:
        print("  native_spec", s)
