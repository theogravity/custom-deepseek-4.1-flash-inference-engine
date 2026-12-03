"""Compare the serialized common prefix of the authenticated Round 55 shape trials."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


RECEIPT_SHA256 = "2dad6e44d42603bcba415b6bdf3f56b78b15c298921559aa9d4e8daa5d3d8027"
SHORT = 1600
LONG = 1792
OWNERS = ((2, 2), (8, 2), (14, 2), (20, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_snapshot(folder, run, position):
    ref = run["payloads"][str(position)]["target"]
    key = ref["content_key"]
    path = folder / "run3" / run["run"] / "prefix-scratch" / (key + ".kv")
    data = path.read_bytes()
    payload = memoryview(data)[72:]
    require(data[:8] == b"DS4KV004" and data[8:40].hex() == key, "invalid enclosing header")
    require(data[40:72].hex() == ref["payload_sha256"] == hashlib.sha256(payload).hexdigest(),
            "payload disagrees with original Round 55 receipt")
    require(len(payload) == ref["payload_bytes"] and payload[:8] == b"DS4ATT01" and
            int.from_bytes(payload[8:16], "little") == position, "unexpected target layout")
    offset = 16

    def take(rows, stride):
        nonlocal offset
        out = np.frombuffer(payload, dtype=np.uint8, count=rows * stride, offset=offset)
        offset += rows * stride
        return out.reshape(rows, stride)

    windows = [take(127, 1024) for layer in range(40)]
    packed = {}
    for layer, ratio in OWNERS:
        require(position % ratio == 0, "pending compressor row")
        for field, stride in (("values", 584), ("index", 132)):
            packed[layer, field] = take(position // ratio, stride)
    require(offset == len(payload), "unexpected trailing target data")
    return windows, packed


def measure(left, right, *, row_start):
    changed = np.not_equal(left, right)
    rows = np.flatnonzero(changed.any(axis=1))
    return {"rows_compared": len(left), "rows_different": len(rows),
            "bytes_different": int(np.count_nonzero(changed)),
            "first_changed_row": row_start + int(rows[0]) if len(rows) else None}


def compare(left, right, *, same_position):
    windows = None
    if same_position:
        windows = [dict(layer=i, **measure(x, y, row_start=LONG - len(x)))
                   for i, (x, y) in enumerate(zip(left[0], right[0], strict=True))]
    records = []
    for layer, ratio in OWNERS:
        boundary = SHORT // ratio
        for field in ("values", "index"):
            x, y = left[1][layer, field], right[1][layer, field]
            entry = dict(layer=layer, tokens_per_row=ratio, field=field,
                         prefix=measure(x[:boundary], y[:boundary], row_start=0))
            if same_position:
                entry["suffix"] = measure(x[boundary:], y[boundary:], row_start=boundary)
            records.append(entry)
    return dict(windows=windows, packed=records)


def padding_effect(natural, padded, cold):
    """Direct three-way comparison at the shared 1,792-token snapshot boundary."""
    fields = {}
    for field in ("values", "index"):
        key = (2, field)
        n, p, c = (snapshot[1][key] for snapshot in (natural, padded, cold))
        boundary = SHORT // 2
        nb = (n[:boundary] != c[:boundary]).any(axis=1)
        pb = (p[:boundary] != c[:boundary]).any(axis=1)
        fields[field] = dict(
            prefix_rows_changed_by_padding=int((n[:boundary] != p[:boundary]).any(axis=1).sum()),
            prefix_rows_repaired=np.flatnonzero(nb & ~pb).tolist(),
            prefix_rows_newly_different=np.flatnonzero(~nb & pb).tolist(),
            suffix_bytes_changed_by_padding=int(np.count_nonzero(n[boundary:] != p[boundary:])),
        )
    return dict(layer2=fields, layer1_window_bytes_changed_by_padding=int(
        np.count_nonzero(natural[0][1] != padded[0][1])))


def analyze(receipt, archive):
    raw = receipt.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RECEIPT_SHA256, "wrong Round 55 receipt")
    runs = json.loads(raw)["shape"]["runs"]
    require([r["arm"] for r in runs] == ["bare-restore", "pad-restore", "bare-restore",
                                         "bare-cold", "pad-cold"], "unexpected original arm order")
    snapshots = [{p: read_snapshot(archive, r, p) for p in (SHORT, LONG)} for r in runs]
    # The two bare restores are independent boots. Cold geometry is unchanged in both cold runs.
    for p in (SHORT, LONG):
        require(runs[0]["payloads"][str(p)] == runs[2]["payloads"][str(p)], "bare restore controls disagree")
    require(runs[3]["payloads"][str(LONG)] == runs[4]["payloads"][str(LONG)], "cold controls disagree")
    comparisons = {}
    cold = snapshots[3][LONG]
    for idx, label in ((0, "natural"), (1, "padded")):
        comparisons[label + "_producer_vs_cold"] = compare(snapshots[idx][SHORT], cold, same_position=False)
        comparisons[label + "_restore_vs_cold"] = compare(snapshots[idx][LONG], cold, same_position=True)
    return dict(source_receipt_sha256=RECEIPT_SHA256, producer_rows=SHORT, consumer_rows=LONG,
                controls_checked=[r["run"] for r in runs], comparisons=comparisons,
                padding_effect=padding_effect(snapshots[0][LONG], snapshots[1][LONG], cold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.receipt, args.archive), indent=2))
