"""Summarise lazy-capacity gate runs. Usage: python3 -I gates_summary.py <dir> <label>...
Per label: min free VRAM per GPU over the run (.vram), the .meta fault/OOM line, and for each long-context
JSONL (<label>.jsonl, <label>-100k.jsonl, <label>-400k.jsonl, <label>-needles-400k.jsonl): prime seconds, per-wave
aggregate tok/s, completion tokens, and a digest of the content+reasoning hashes per wave (for control/candidate identity)."""
import hashlib, json, re, sys
from pathlib import Path
d = Path(sys.argv[1])
def vmin(p):
    m = {}
    for line in p.read_text().splitlines():
        for i, f in re.findall(r"(\d+), (\d+)", line):
            m[i] = min(m.get(i, 1 << 30), int(f))
    return m
for label in sys.argv[2:]:
    out = {"label": label}
    meta = (d / f"{label}.meta").read_text()
    out["meta"] = dict(re.findall(r"(\w+)=(\S+)", " ".join(l for l in meta.splitlines() if re.match(r"(cores_copied|out_of_memory|xid_|rc=)", l))))
    out["vram_min"] = vmin(d / f"{label}.vram")
    for suffix in ("", "-100k", "-400k"):
        p = d / f"{label}{suffix}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")]
        r = {}
        for x in recs:
            dig = hashlib.sha256("".join(o["content_sha256"] + o["reasoning_sha256"] for o in x.get("outputs", [])).encode()).hexdigest()[:8]
            if x.get("kind") == "prime":
                r["prime_s"] = round(x["seconds"], 1); r["prime_digest"] = dig
            elif x.get("kind") == "wave":
                r.setdefault("waves", []).append({"tok_s": x["aggregate_tok_s"], "tokens": x["completion_tokens"], "digest": dig, "unfinished": sum(1 for o in x["outputs"] if not o.get("done"))})
        out[suffix or "run"] = r
    p = d / f"{label}-needles-400k.jsonl"
    if p.exists():
        out["needles_400k"] = [json.loads(l) for l in p.read_text().splitlines() if '"summary"' in l]
    print(json.dumps(out))
