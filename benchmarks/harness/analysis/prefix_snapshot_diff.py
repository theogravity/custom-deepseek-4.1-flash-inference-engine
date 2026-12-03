"""Compare persisted round 43 snapshots for the same prefix across three boots."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def inspect(folder):
    snapshots = {}
    for p in folder.glob("*.kv"):
        with p.open("rb") as f:
            header = f.read(72)
            kind = f.read(8)
            pos = int.from_bytes(f.read(8), "little")
            if (header[:8] != b"DS4KV004" or header[8:40].hex() != p.stem or
                    kind not in (b"DS4ATT01", b"DS4DRF01") or pos == 0):
                raise ValueError(f"invalid snapshot header in {p.name}")
            f.seek(72)
            if hashlib.file_digest(f, "sha256").digest() != header[40:72]:
                raise ValueError(f"invalid payload checksum in {p.name}")
        snapshots[p.stem] = (kind.decode(), pos, header[40:72])
    if not snapshots:
        raise ValueError(f"empty snapshot directory: {folder}")
    return snapshots


def first_window(a, b, pos):
    # DS4ATT01 stores 40 chronological windows after its 16-byte header.
    size = min(pos, 127) * 512 * 2
    with a.open("rb") as left, b.open("rb") as right:
        left.seek(88)
        right.seek(88)
        for layer in range(40):
            x, y = left.read(size), right.read(size)
            if min(len(x), len(y)) != size:
                raise ValueError("truncated attention window")
            if x != y:
                return layer
    return None


def compare(folders):
    a, b, c = (inspect(f) for f in folders)
    rows = Counter()
    for key in a.keys() & b.keys() & c.keys():
        old, new, repeat = a[key], b[key], c[key]
        if not old[:2] == new[:2] == repeat[:2]:
            raise ValueError("same key resolved to different payload types or positions")
        kind, pos = old[:2]
        outcome = "all_identical" if old == new == repeat else "candidate_differs" if old == repeat else "controls_differ"
        layer = -1
        if outcome == "candidate_differs" and kind == "DS4ATT01":
            paths = [f / (key + ".kv") for f in folders[:2]]
            found = first_window(*paths, pos)
            layer = found if found is not None else -1
        rows[kind, pos, outcome, layer] += 1
    return dict(files_per_arm=[len(d) for d in (a, b, c)], common_keys=sum(rows.values()),
                rows=[dict(kind=k, pos=p, outcome=o, first_different_window=None if l < 0 else l, count=n)
                      for (k, p, o, l), n in sorted(rows.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=3, metavar="PREFIX_DIR")
    print(json.dumps(compare(parser.parse_args().folders), indent=2))
