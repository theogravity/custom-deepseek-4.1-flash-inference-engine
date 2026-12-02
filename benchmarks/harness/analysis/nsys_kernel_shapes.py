#!/usr/bin/env python3
"""Distinct launch shapes (grid, block) per kernel: kernels with many shapes take per-step sizes
(batch rows, context length) and cannot be captured into a fixed CUDA graph as they are."""
import collections, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id,value from StringIds"))
g = collections.defaultdict(collections.Counter); cnt = collections.Counter()
for n, gx, gy, gz, bx in db.execute("select shortName,gridX,gridY,gridZ,blockX from CUPTI_ACTIVITY_KIND_KERNEL"):
    g[names[n]][(gx, gy, gz, bx)] += 1; cnt[names[n]] += 1
for d, c, k in sorted(((len(v), cnt[k], k) for k, v in g.items()), reverse=True)[:40]:
    print(f"{d:5} shapes {c:7} launches  {k[:70]}")
