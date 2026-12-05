"""Summarise candidate-r68 flag arms. Usage: python3 -I summarize.py <dir> <label>...
Per coding arm: prime s and hashes vs the reference, coding median upstream / whole-wave tok/s over the measured waves
(1-6) and hash identity with the vllm-gap A1 run, step-timing and MoE census means inside the coding window, 25k C6
mean of measured waves (1-6) and its hash signature, decode_expert_fills per phase, free-VRAM minima per phase,
OOM / scratch-recovery / fatal lines and Xid."""
import gzip, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median, mean

d = Path(sys.argv[1])
PRIME = ["1aaacc0f", "8f09b580", "5d7f1662", "88a83d2a", "5ce94bd7", "a104425f"]
A1 = ["330a1176", "61e41661", "206acbcb", "c9d782ad", "5030dfb0", "185f7089"]
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
def meta(label):
    return (d / f"{label}.meta").read_text() if (d / f"{label}.meta").exists() else ""
def stamp(m, key):
    x = re.search(rf"{key}\S* (\S+T\S+)", m) or re.search(rf"{key}=\S+(?: \S+=\S+)* (\S+T\S+)", m)
    return datetime.fromisoformat(x.group(1)) if x else None
def fills(label, phase):
    p = d / f"{label}.metrics-{phase}.json"
    try:
        return json.loads(p.read_text()).get("decode_arena", {}).get("decode_expert_fills")
    except Exception:
        return None
def vram_phases(label, edges):
    p = d / f"{label}.vram"
    if not p.exists():
        return {}
    day = edges[0][1].date() if edges and edges[0][1] else None
    out = {}
    for line in p.read_text().splitlines():
        parts = line.split(" ", 1)
        if len(parts) < 2 or not day:
            continue
        t = datetime.fromisoformat(f"{day}T{parts[0]}").replace(tzinfo=edges[0][1].tzinfo)
        ph = None
        for name, t0, t1 in edges:
            if t0 and t1 and t0 <= t <= t1:
                ph = name
        if not ph:
            continue
        for idx, free in re.findall(r"(\d+), (\d+)", parts[1]):
            k = (ph, idx)
            out[k] = min(out.get(k, 1 << 30), int(free))
    res = {}
    for (ph, idx), v in sorted(out.items()):
        res.setdefault(ph, {})[idx] = v
    return res
for label in sys.argv[2:]:
    m = meta(label)
    out = {"label": label}
    a = re.search(r"args=(.*)", m); out["args"] = a.group(1).replace("DS4_STEP_TIMING=1 DS4_MOE_STATS=1 ", "") if a else ""
    pr = lines(d / f"{label}.prime.jsonl")
    if pr:
        out["prime_s"] = round(pr[0]["seconds"], 1)
        out["prime_hash_ok"] = [r["sha256"][:8] for r in pr[0]["rows"]] == PRIME
    waves = [r for r in lines(d / f"{label}.jsonl") if "aggregate_decode_tok_s" in r]
    meas = [r for r in waves if not r["warmup"]]
    if meas:
        out["median_up"] = round(median(r["aggregate_decode_tok_s"] for r in meas), 1)
        out["median_wall"] = round(median(r["wall_tok_s"] for r in meas), 1)
        out["waves_up"] = [round(r["aggregate_decode_tok_s"], 1) for r in waves]
        out["hash_A1"] = f"{sum(1 for r in waves for i, x in enumerate(r['rows']) if x['sha256'][:8] == A1[i])}/{6 * len(waves)}"
    c6 = lines(d / f"{label}-c6-25k-c6.jsonl")
    c6m = [r for r in c6 if not r.get("warmup") and "shared_tok_s" in r]
    if c6m:
        out["c6_mean"] = round(mean(r["shared_tok_s"] for r in c6m), 1)
        out["c6_waves"] = [round(r["shared_tok_s"]) for r in c6]
        out["c6_sig"] = "".join(x.get("content_sha256", "")[:2] + x.get("reasoning_sha256", "")[:2] for r in c6 for x in r.get("rows", []))
    tb, ts_, tp, tc, tf = stamp(m, "boot_start"), stamp(m, "serving"), stamp(m, "phase_prime"), stamp(m, "phase_coding"), stamp(m, "phase_final")
    if tb and ts_:
        out["boot_s"] = round((ts_ - tb).total_seconds())
    f0, f1, f2 = fills(label, "prime"), fills(label, "coding"), fills(label, "final")
    if f0 is not None and f1 is not None:
        out["fills_coding"] = f1 - f0
        if f2 is not None:
            out["fills_25k"] = f2 - f1
    out["vram_min"] = vram_phases(label, [("prime", ts_, tp), ("coding", tp, tc), ("25k", tc, tf)])
    lp = d / f"{label}.server.log.gz"
    if lp.exists() and tp and tc:
        st, cen = [], {"draft": [], "verify": []}
        for l in gzip.open(lp, "rt", errors="replace"):
            if not l[:4].isdigit():
                continue
            if "step-timing" not in l and "moe pass=" not in l:
                continue
            t = datetime.fromisoformat(l.split()[0][:26] + "+00:00")
            if not (tp <= t <= tc):
                continue
            kv = dict(re.findall(r"(\w+)=([\d.]+)", l))
            if "step-timing" in l:
                st.append(kv)
            else:
                k = re.search(r"pass=(\w+)", l).group(1)
                if k in cen:
                    cen[k].append(kv)
        if st:
            out["step"] = {k: round(mean(float(s[k]) for s in st), 2) for k in ("sessions", "draft_width", "draft_ms", "forward_ms", "finish_ms")}
        for k, v in cen.items():
            if v:
                out[f"{k}_pass"] = {"n": len(v), "uploads": round(mean(float(x["expert_uploads"]) for x in v), 2),
                                    "uploads_sum": int(sum(float(x["expert_uploads"]) for x in v)),
                                    "draft_slots": round(mean(float(x["draft_slots"]) for x in v)),
                                    "peer_draft_slots": round(mean(float(x["peer_draft_slots"]) for x in v)),
                                    "full_slots": round(mean(float(x["full_slots"]) for x in v)),
                                    "peer_full_slots": round(mean(float(x["peer_full_slots"]) for x in v))}
    for k in ("out_of_memory_lines", "moe_oom_retry_lines", "exhausted", "scratch_recovery_lines", "fatal_lines", "cores_copied", "xid_before", "xid_after", "rc"):
        x = re.search(rf"{k}=(\S+)", m)
        if x:
            out[k] = x.group(1)
    print(json.dumps(out))
