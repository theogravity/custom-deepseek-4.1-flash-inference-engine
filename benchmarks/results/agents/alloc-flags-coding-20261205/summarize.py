"""Summarise alloc-flags coding arms. Usage: python3 -I summarize.py <dir> <label>...
Per arm: prime s, coding median upstream / whole-wave tok/s over measured waves (1-6), hash identity
with the vllm-gap A1 run, step-timing averages inside the coding window, 25k C6 mean, VRAM minima."""
import json, re, sys
from datetime import datetime
from pathlib import Path
from statistics import median, mean

d = Path(sys.argv[1])
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def vram_min(p):
    m = {}
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        for idx, free in re.findall(r"(\d+), (\d+)", line):
            m[idx] = min(m.get(idx, 1 << 30), int(free))
    return m
def ts(s):
    return datetime.fromisoformat(s)
for label in sys.argv[2:]:
    meta = (d / f"{label}.meta").read_text() if (d / f"{label}.meta").exists() else ""
    out = {"label": label}
    pr = lines(d / f"{label}.prime.jsonl")
    if pr:
        out["prime_s"] = round(pr[0]["seconds"], 1)
    recs = lines(d / f"{label}.jsonl")
    waves = [r for r in recs if "wave" in r and "aggregate_decode_tok_s" in r]
    meas = [r for r in waves if not r["warmup"]]
    if meas:
        out["median_up"] = round(median(r["aggregate_decode_tok_s"] for r in meas), 1)
        out["median_wall"] = round(median(r["wall_tok_s"] for r in meas), 1)
        out["waves_up"] = [round(r["aggregate_decode_tok_s"], 1) for r in waves]
        out["hash_match_A1"] = f"{sum(1 for r in waves for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{6 * len(waves)}"
    m1 = re.search(r"prime_wall_s=\S+ prime_rc=\d+ (\S+)", meta); m2 = re.search(r"coding_rc=\d+ (\S+)", meta)
    log = d / f"{label}.server.log"
    if m1 and m2 and log.exists():
        t0, t1 = ts(m1.group(1)), ts(m2.group(1))
        st = []
        for l in log.read_text(errors="replace").splitlines():
            if "step-timing" in l:
                t = datetime.fromisoformat(l.split()[0][:26] + "+00:00") if l[:4].isdigit() else None
                if t and t0 <= t <= t1:
                    st.append(dict(re.findall(r"(\w+)=([\d.]+)", l)))
        if st:
            out["step_timing_coding"] = {k: round(mean(float(s[k]) for s in st), 2) for k in ("sessions", "base_rows", "draft_width", "draft_ms", "forward_ms", "finish_ms")} | {"windows": len(st)}
    c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
    c6w = [r["shared_tok_s"] for r in c6 if not r.get("warmup") and "shared_tok_s" in r]
    if c6w:
        out["c6_25k_mean"] = round(mean(c6w), 1); out["c6_25k_waves"] = [round(w) for w in c6w]
        out["c6_hashes"] = [x.get("content_sha256", "")[:8] for r in c6 if not r.get("warmup") for x in r.get("rows", [])][:6]
    out["vram_min_arm"] = vram_min(d / f"{label}.vram"); out["vram_min_c6"] = vram_min(d / f"{label}-c6-25k.vram")
    out["xid"] = re.findall(r"xid_(?:before|after)=(\d+)", meta)
    out["oom_retry_lines"] = sum(1 for l in log.read_text(errors="replace").splitlines() if "MoE allocation OOM" in l) if log.exists() else None
    print(json.dumps(out))
