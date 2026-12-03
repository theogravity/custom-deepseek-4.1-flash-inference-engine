"""Describe the visible and reasoning phases of an audited native streaming benchmark wave.

Pass its wave/observation directory. Durations are client receipt times. This
reads the existing R57-style client records after their normal raw-stream audit.
"""
import argparse
import hashlib
import json
from pathlib import Path


CHANNELS = ("reasoning_content", "content")
ROUND58_MANIFEST = "cdd4f4184f51b8124dd161d63516584c729cd4f0accd1f39167f2a137e99cadc"


def summarize(observation):
    wave = json.loads((observation / "wave.json").read_bytes())
    sent = json.loads((observation / "sentinel.json").read_bytes())
    if wave["status"] != "passed" or sent["ok"] is not True:
        raise ValueError("wave did not complete")
    output = [(e["ns"], e["kind"]) for e in sent["events"] if e["kind"] in CHANNELS]
    times = [time for time, _ in output]
    if not times or times != sent["output_ns"] or times != sorted(times):
        raise ValueError("channel events disagree with the audited output timeline")
    start = sent["begin_ns"]
    if not start <= times[0] <= times[-1] <= sent["done_ns"]:
        raise ValueError("output outside the request interval")
    gaps = list(zip(output, output[1:]))
    timing = wave["timing"]
    window_name = "through_last_cold_done" if wave["level"] else "sentinel_after_trigger"
    window = timing[window_name]
    left, right = window["start_ns"], window["end_ns"]
    if right < left:
        raise ValueError("backward observation window")
    overlapping = [(a, b) for a, b in gaps if b[0] > left and a[0] < right]
    longest = max(overlapping, key=lambda gap: gap[1][0] - gap[0][0], default=None)
    interval = [event[0] for event in longest] if longest else None
    duration = interval[1] - interval[0] if interval else None
    if interval != window["longest_interval_ns"] or duration != window["longest_ns"]:
        raise ValueError("longest interval disagrees with the audited gap")

    channels = {}
    for channel in CHANNELS:
        received = [time for time, kind in output if kind == channel]
        channel_gaps = [end - begin for begin, end in zip(received, received[1:])]
        channels[channel] = dict(
            nonempty_deltas=len(received),
            first_from_request_ns=received[0] - start if received else None,
            max_adjacent_gap_ns=max(channel_gaps, default=None),
        )
    first_visible = channels["content"]["first_from_request_ns"]
    return dict(
        fixture=wave["index"], cold_peers=wave["level"], channels=channels,
        gap_window=window_name, fully_observed=times[0] <= left <= right <= times[-1],
        first_visible_minus_last_cold_done_ns=(
            first_visible + start - right if first_visible is not None and wave["level"] else None
        ),
        longest_gap_ns=window["longest_ns"],
        longest_gap_channels=[event[1] for event in longest] if longest else None,
    )


def round58(archive):
    """Reproduce the selected Round 58 triplicates from their original archive."""
    manifest = (archive / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != ROUND58_MANIFEST:
        raise ValueError("unexpected Round 58 archive manifest")
    files = json.loads(manifest)["files"]

    def checked(path):
        data = path.read_bytes()
        signature = [len(data), hashlib.sha256(data).hexdigest()]
        if signature != files[str(path.relative_to(archive))]:
            raise ValueError(f"archive file differs: {path}")
        return data

    selection = json.loads(checked(archive / "public-results.json"))["selected_brackets"]
    runs = []
    for bracket in selection:
        directory = "original/r58/runner" if bracket["original"] else "continuation"
        root = archive / directory
        attempts = map(json.loads, checked(root / "attempts.jsonl").splitlines())
        trials = [a for a in attempts if a["state"] == "verified" and a["index"] == bracket["index"]]
        if [trial["mode"] for trial in trials] != ["off", "on", "off"]:
            raise ValueError("selected fixture lacks its original triplicate")
        for order, trial in enumerate(trials):
            observation = root / trial["trial"] / "wave/observation"
            for name in ("wave.json", "sentinel.json", "sentinel.sse"):
                checked(observation / name)
            row = summarize(observation)
            if row["fixture"] != bracket["index"] or not row["fully_observed"]:
                raise ValueError("incomplete selected fixture")
            runs.append(dict(order=order, mode=trial["mode"], **row))
    if len(runs) != 36:
        raise ValueError("incomplete Round 58 selection")
    return dict(
        archive_manifest_sha256=ROUND58_MANIFEST,
        scope="Retrospective warm-stream receipt times in the 36 selected Round 58 boots",
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("observation", type=Path, nargs="?", help="audited wave/observation directory")
    source.add_argument("--round58-archive", type=Path, help="project all 36 original selected observations")
    args = parser.parse_args()
    result = round58(args.round58_archive) if args.round58_archive else summarize(args.observation)
    print(json.dumps(result, indent=2, allow_nan=False))
