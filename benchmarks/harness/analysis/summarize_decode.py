#!/usr/bin/env python3
"""Summarize edit_scaling.py decode runs: mean shared tok/s over the non-warm-up waves, per file,
plus the first output hashes (equal hashes = identical outputs across two runs)."""
import json, statistics, sys
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if l.startswith("{")]
    waves = [r["shared_tok_s"] for r in rows if not r.get("warmup") and "shared_tok_s" in r]
    hashes = [x.get("content_sha256", "")[:8] for r in rows if not r.get("warmup") for x in r.get("rows", [])]
    if waves:
        print(f"{path}: waves {[round(w) for w in waves]} mean {statistics.mean(waves):.1f} tok/s; hashes {hashes[:4]}")
