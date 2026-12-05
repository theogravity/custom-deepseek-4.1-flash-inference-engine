"""Decode-arena counters per phase. Usage: python3 -I arena_counters.py <dir> <label>...
Reads <label>.metrics-prime.json, -coding.json and -final.json (/metrics snapshots after the prime, after the
coding waves, after the 25k C6 check). Reports decode_arena deltas per phase, decode_expert_fills per committed
token (coding: sum of row outputs in <label>.jsonl; 25k: completion tokens in <label>-c6-25k-c6.jsonl), and the
per-device high water / limit. Prints {} for arms whose image has no decode_arena block."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
KEYS = ("arena_hits", "arena_grows", "arena_fallbacks", "arena_evicted_buffers", "arena_aged_buffers", "arena_released_buffers", "decode_expert_fills")
def snap(label, phase):
    p = d / f"{label}.metrics-{phase}.json"
    try:
        return json.loads(p.read_text()).get("decode_arena")
    except Exception:
        return None
def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip().startswith("{")] if p.exists() else []
for label in sys.argv[2:]:
    a, b, c = snap(label, "prime"), snap(label, "coding"), snap(label, "final")
    out = {"label": label}
    if not (a and b and c):
        print(json.dumps(out | {"decode_arena": None})); continue
    coding_tokens = sum(x.get("output", 0) for r in lines(d / f"{label}.jsonl") if "rows" in r and "wave" in r for x in r["rows"])
    c6_tokens = sum(x.get("usage", {}).get("completion_tokens", 0) for r in lines(d / f"{label}-c6-25k-c6.jsonl") for x in r.get("rows", []))
    out["enabled"] = c["enabled"]
    out["prime"] = {k: a[k] for k in KEYS}
    out["coding"] = {k: b[k] - a[k] for k in KEYS}
    out["c6"] = {k: c[k] - b[k] for k in KEYS}
    out["coding_tokens"], out["c6_tokens"] = coding_tokens, c6_tokens
    out["fills_per_token_coding"] = round(out["coding"]["decode_expert_fills"] / coding_tokens, 4) if coding_tokens else None
    out["fills_per_token_c6"] = round(out["c6"]["decode_expert_fills"] / c6_tokens, 4) if c6_tokens else None
    out["high_water_mib"] = {s["device"]: round(s["arena_high_water"] / 2**20) for s in c["devices"]}
    out["bytes_mib"] = {ph: {s["device"]: round(s["arena_bytes"] / 2**20) for s in x["devices"]} for ph, x in (("prime", a), ("coding", b), ("final", c))}
    out["limit_mib"] = {s["device"]: round(s["arena_limit"] / 2**20) for s in c["devices"]}
    print(json.dumps(out))
