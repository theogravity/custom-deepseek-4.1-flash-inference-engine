#!/usr/bin/env python3
"""Build a cold-expert plan from DS4_EXPERT_STATS counts.

usage: make_plan.py <expert-stats.json> <cold experts> [--decode-weight W] [--out plan.json]

Ranks every (layer, expert) by weighted routing count (decode counts weighted W,
prompt counts 1) and marks the lowest-ranked `cold experts` as cold. Output has the
shape the engine loads: {"cold": {"<layer>": [expert ids]}}.
"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("stats")
ap.add_argument("cold", type=int)
ap.add_argument("--decode-weight", type=float, default=50.0,
                help="one decode routing counts this many prompt routings (decode tokens are "
                     "latency-critical and per-token; prompt chunks touch nearly every expert)")
ap.add_argument("--out", default="plans/cold-local.json")
a = ap.parse_args()

d = json.load(open(a.stats))
L, E = d["layers"], d["experts"]
score = []
for l in range(L):
    for e in range(E):
        s = a.decode_weight * d["decode"][l][e] + d["prompt"][l][e]
        score.append((s, l, e))
score.sort()
cold = {}
for s, l, e in score[: a.cold]:
    cold.setdefault(str(l), []).append(e)
for v in cold.values():
    v.sort()
dec_total = sum(sum(r) for r in d["decode"]); pro_total = sum(sum(r) for r in d["prompt"])
dec_cold = sum(d["decode"][int(l)][e] for l, v in cold.items() for e in v)
pro_cold = sum(d["prompt"][int(l)][e] for l, v in cold.items() for e in v)
json.dump({"source": f"{a.stats}: {a.cold} coldest of {L*E} by {a.decode_weight}*decode+prompt",
           "cold": cold}, open(a.out, "w"))
print(f"{a.cold} cold experts -> {a.out}; per layer min/max {min(len(v) for v in cold.values())}/{max(len(v) for v in cold.values())}")
print(f"decode routings on cold experts: {100*dec_cold/max(dec_total,1):.2f}% of {dec_total}; prompt routings: {100*pro_cold/max(pro_total,1):.2f}% of {pro_total}")
