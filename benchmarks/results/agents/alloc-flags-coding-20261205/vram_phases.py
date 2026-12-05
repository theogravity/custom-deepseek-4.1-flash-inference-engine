"""Free-VRAM minima per phase (boot, prime, coding, 25k C6 incl. its own sampler file) from the 2 s sampler, with sample times
interpolated between the arm's start and end stamps in .meta. Usage: python3 -I vram_phases.py <dir> <label>..."""
import re, sys
from datetime import datetime
from pathlib import Path
d = Path(sys.argv[1])
for label in sys.argv[2:]:
    meta = (d / f"{label}.meta").read_text()
    g = lambda pat: datetime.fromisoformat(re.search(pat, meta).group(1))
    start, end = g(r"^start (\S+)"), g(r"rc=\d+ end (\S+)")
    serving, prime, coding, c6end = g(r"serving (\S+)"), g(r"prime_rc=\d+ (\S+)"), g(r"coding_rc=\d+ (\S+)"), g(r"c6_rc=\d+ (\S+)")
    rows = [dict(re.findall(r"(\d+), (\d+)", l)) for l in (d / f"{label}.vram").read_text().splitlines() if l.strip()]
    span = (end - start).total_seconds() / max(len(rows), 1)
    phases = {"boot": (start, serving), "prime": (serving, prime), "coding": (prime, coding), "c6_25k": (coding, c6end)}
    out = {}
    for name, (a, b) in phases.items():
        sel = [r for i, r in enumerate(rows) if a <= start.__class__.fromtimestamp(start.timestamp() + i * span, start.tzinfo) <= b]
        out[name] = {k: min(int(r[k]) for r in sel if k in r) for k in ("1", "2")} if sel else None
    c6 = [dict(re.findall(r"(\d+), (\d+)", l)) for l in (d / f"{label}-c6-25k.vram").read_text().splitlines() if l.strip()]
    out["c6_25k"] = {k: min([int(r[k]) for r in c6 if k in r] + [out["c6_25k"][k]] if out["c6_25k"] else []) for k in ("1", "2")}
    print(label, out)
