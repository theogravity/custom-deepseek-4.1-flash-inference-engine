#!/usr/bin/env python3
"""Measure native C1–C6 decode on the frozen independent long agent histories."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import threading
from time import monotonic, sleep
from types import SimpleNamespace

from six_streams import MODEL, PROMPTS, api_keys, chat_ids, check_output, http, id_digest, load_tokenizer, payload, query, stream


# Prometheus families recorded in --external mode (vLLM 0.23-era names). Prefix
# matching keeps renamed or new variants (e.g. per-source splits) visible.
PROM_PREFIXES = ("vllm:prefix_cache_", "vllm:external_prefix_cache_", "vllm:prompt_tokens",
                 "vllm:num_preemptions", "vllm:request_success", "vllm:spec_decode_",
                 "vllm:generation_tokens", "vllm:num_requests_running", "vllm:num_requests_waiting")
PROM_SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+-?\d+)?$')
PROM_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
SETTLE_S = 5.0


def parse_prom(text):
    """Map (name, sorted labels) -> (kind, value) for the recorded families.

    Histogram/summary _bucket/_sum/_count series and every _created timestamp
    are skipped. Kind comes from # TYPE; undeclared _total samples count as
    counters, anything else as gauges (never differenced).
    """
    types, out = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            parts = line.split()
            if len(parts) >= 4:
                types[parts[2]] = parts[3]
            continue
        if not line.strip() or line.startswith("#"):
            continue
        match = PROM_SAMPLE.match(line.strip())
        if not match:
            continue
        name, labels, value = match.groups()
        if not (name.startswith(PROM_PREFIXES) or "lmcache" in name):
            continue
        if name.endswith(("_bucket", "_created", "_sum", "_count")):
            continue
        family = name[:-len("_total")] if name.endswith("_total") else name
        declared = types.get(name) or types.get(family)
        if declared in ("histogram", "summary", "gaugehistogram"):
            continue
        kind = "gauge" if declared == "gauge" or (declared is None and not name.endswith("_total")) else "counter"
        try:
            number = float(value)
        except ValueError:
            continue
        key = (name, tuple(sorted(PROM_LABEL.findall(labels or ""))))
        out[key] = (kind, number)
    return out


def prom_counters(base, key):
    """Scrape vLLM's Prometheus /metrics: (parsed series, None) or ({}, error text)."""
    try:
        with http(base, "/metrics", key) as resp:
            return parse_prom(resp.read().decode()), None
    except Exception as exc:  # recorded per wave, then enforced by the wave checks
        return {}, f"{type(exc).__name__}: {exc}"


def series_name(key):
    name, labels = key
    return name + ("{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}" if labels else "")


def metric_sum(series, name, **labels):
    """Sum one family over every label set that matches the given labels; None if absent."""
    found = [value for (n, ls), (_, value) in series.items()
             if n == name and all(dict(ls).get(k) == v for k, v in labels.items())]
    return sum(found) if found else None


def counter_delta(before, after):
    """Counter deltas keyed (name, labels); None unless both scrapes have data."""
    if not before or not after:
        return None
    return {k: value - before.get(k, ("counter", 0.0))[1]
            for k, (kind, value) in after.items() if kind == "counter"}


def by_label(delta, name, label):
    out = {}
    for (n, labels), value in delta.items():
        if n == name:
            tag = dict(labels).get(label, "")
            out[tag] = out.get(tag, 0.0) + value
    return out


def busy(series):
    """running + waiting requests, or None when the gauges are missing."""
    running = metric_sum(series, "vllm:num_requests_running")
    waiting = metric_sum(series, "vllm:num_requests_waiting")
    return None if running is None or waiting is None else running + waiting


def require_idle(series, error, wave):
    if error:
        raise RuntimeError(f"wave {wave}: cannot verify the server is idle, /metrics failed: {error}")
    load = busy(series)
    if load is None:
        raise RuntimeError(f"wave {wave}: /metrics lacks vllm:num_requests_running/waiting gauges")
    if load:
        raise RuntimeError(f"wave {wave}: server not idle before the wave "
                           f"(running+waiting={load:g}); another client is using it")


def finished(delta):
    return by_label(delta, "vllm:request_success_total", "finished_reason")


def settled(series, before, clients):
    delta = counter_delta(before, series)
    return (delta is not None and metric_sum(series, "vllm:num_requests_running") == 0
            and finished(delta).get("length", 0) == clients)


def settle(base, key, before, clients, timeout=SETTLE_S):
    """Poll /metrics until no request is running and all clients count as finished."""
    deadline = monotonic() + timeout
    while True:
        after, error = prom_counters(base, key)
        if (not error and settled(after, before, clients)) or monotonic() >= deadline:
            return after, error
        sleep(0.1)


def wave_checks(before, after, error, clients, expected_reuse):
    """Summarise one external wave's Prometheus deltas; returns (record, errors)."""
    record = dict(metrics_error=error, counters_delta=None)
    delta = None if error else counter_delta(before, after)
    if delta is None:
        return record, [f"no counter delta (metrics_error={error!r}, before={len(before)} after={len(after)} series)"]
    errors = []
    record["counters_delta"] = {series_name(k): v for k, v in sorted(delta.items())}
    record["gauges_after"] = {series_name(k): v for k, (kind, v) in sorted(after.items()) if kind == "gauge"}
    reasons = finished(delta)
    record["finished_reasons"] = reasons
    if reasons.get("length", 0) != clients:
        errors.append(f"request_success_total{{finished_reason=length}} delta {reasons.get('length', 0):g} != {clients}")
    others = {k: v for k, v in reasons.items() if k != "length" and v}
    if others:
        errors.append(f"unexpected finished reasons {others}")
    running = metric_sum(after, "vllm:num_requests_running")
    waiting = metric_sum(after, "vllm:num_requests_waiting")
    if running != 0 or waiting != 0:
        errors.append(f"requests still running/waiting after the wave: {running}/{waiting}")
    preemptions = _sum_delta(delta, "vllm:num_preemptions_total")
    record["preemptions"] = preemptions
    if preemptions is None:
        errors.append("missing vllm:num_preemptions_total")
    elif preemptions:
        errors.append(f"{preemptions:g} preemptions during the wave")
    sources = by_label(delta, "vllm:prompt_tokens_by_source_total", "source")
    reused = (sources.get("local_cache_hit", 0.0) + sources.get("external_kv_transfer", 0.0)) if sources else None
    record["prefix"] = dict(
        prompt_tokens_by_source=sources or None, reused_tokens=reused, expected_reused_tokens=expected_reuse,
        reused_matches_expected=None if reused is None else reused == expected_reuse,
        **{f"{name}_{part}": _sum_delta(delta, f"vllm:{name}_{part}_total")
           for name in ("prefix_cache", "external_prefix_cache") for part in ("queries", "hits")},
        prompt_tokens=_sum_delta(delta, "vllm:prompt_tokens_total"),
        prompt_tokens_cached=_sum_delta(delta, "vllm:prompt_tokens_cached_total"))
    drafts, draft_tokens, accepted = (_sum_delta(delta, f"vllm:spec_decode_num_{part}_total")
                                      for part in ("drafts", "draft_tokens", "accepted_tokens"))
    record["dspark"] = dict(drafts=drafts, draft_tokens=draft_tokens, accepted_tokens=accepted,
                            accepted_per_draft=accepted / drafts if drafts and accepted is not None else None,
                            acceptance_rate=accepted / draft_tokens if draft_tokens and accepted is not None else None)
    record["generation_tokens"] = _sum_delta(delta, "vllm:generation_tokens_total")
    return record, errors


def _sum_delta(delta, name):
    found = [v for (n, _), v in delta.items() if n == name]
    return sum(found) if found else None


def tokenize_ids(base, key, messages):
    """Server-side chat tokenization (vLLM /tokenize) with thinking disabled."""
    body = {"model": MODEL, "messages": messages, "add_generation_prompt": True,
            "chat_template_kwargs": {"thinking": False}}
    result = query(base, "/tokenize", key, body)
    tokens = result["tokens"]
    if result.get("count", len(tokens)) != len(tokens):
        raise ValueError(f"/tokenize count {result.get('count')} != {len(tokens)} tokens")
    return tokens


def prepare(frozen, workload, clients, generation, base, key, tokenizer, external=False):
    programs = list(PROMPTS.values())
    prompts, proofs = [], []
    sessions = frozen["sessions"]
    if frozen["version"] != 1 or len(sessions) != 6 or len({h["prompt_ids_sha256"] for h in sessions}) != 6:
        raise ValueError("expected six distinct frozen histories")
    for agent, history in enumerate(sessions):
        turns = history["messages"]
        if history["agent"] != agent or [m["role"] for m in turns] != ["user", "assistant"]:
            raise ValueError(f"invalid transcript for agent {agent}")
        reply = turns[1]["content"]
        original = chat_ids(tokenizer, turns[:1])
        if (id_digest(original) != history["prompt_ids_sha256"] or len(original) != frozen["input"]
                or hashlib.sha256(reply.encode()).hexdigest() != history["reply_sha256"]
                or not check_output(reply, history["receipts"], agent)[0]):
            raise ValueError(f"frozen prompt or response mismatch for agent {agent}")
        if agent >= clients:
            continue
        if workload == "code":
            ask = programs[agent % len(programs)]
            if agent >= len(programs):
                ask += " Include explanatory code comments."
            messages = turns + [{"role": "user", "content": ask}]
            receipts = []
        else:
            messages = turns[:1]
            receipts = history["receipts"]
        if external:
            ids = chat_ids(tokenizer, messages) if workload == "code" else original
            served = tokenize_ids(base, key, messages)
            if id_digest(served) != id_digest(ids):
                raise ValueError(f"server tokenization differs from the frozen prompt for agent {agent}: "
                                 f"{len(served)} vs {len(ids)} tokens, sha256 {id_digest(served)} != {id_digest(ids)}")
            size = len(served)
        else:
            size = query(base, "/v1/messages/count_tokens", key, payload(messages, generation))["input_tokens"]
            ids = chat_ids(tokenizer, messages) if workload == "code" else original
        if size != len(ids) or not frozen["input"] <= size <= 524288 - generation:
            raise ValueError(f"unexpected prompt size for agent {agent}: {size}")
        prompts.append((messages, receipts, size))
        proofs.append(dict(agent=agent, original_ids_sha256=history["prompt_ids_sha256"],
                           original_reply_sha256=history["reply_sha256"], prompt_ids_sha256=id_digest(ids),
                           input_tokens=size))
    return prompts, proofs


def sample_resident_decode(futures, base, key, clients, started):
    """Estimate committed target tokens/s while every request is in decode."""
    pending = set(futures)
    spans, current = [], []
    while pending:
        _, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
        if len(pending) != clients:
            break
        begin = monotonic()
        state = query(base, "/metrics", key)
        end = monotonic()
        if (state["requests_started"] == started + clients
                and state["logical_active"] == state["active"] == state["decoding"] == clients
                and state["prefilling"] == 0 and state["swapped"] == 0):
            current.append(((begin + end) / 2, state["processed_tokens"], end - begin))
        elif current:
            spans.append(current)
            current = []
    spans.append(current)
    samples = max((s for s in spans if len(s) >= 2),
                  key=lambda s: s[-1][0] - s[0][0], default=[])
    if not samples:
        return None
    seconds = samples[-1][0] - samples[0][0]
    if any(b[1] < a[1] for a, b in zip(samples, samples[1:])):
        raise RuntimeError("committed decode position moved backwards")
    tokens = samples[-1][1] - samples[0][1]
    if seconds < 1 or not tokens:
        return None
    return dict(committed_tokens=tokens, seconds=seconds, tok_s=tokens / seconds,
                samples=len(samples), max_metrics_rtt_ms=max(s[2] for s in samples) * 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, required=True)
    parser.add_argument("--workload", choices=("code", "receipt"), default="code")
    parser.add_argument("--clients", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--output", type=int, default=768)
    parser.add_argument("--rounds", type=int, default=6, help="measured waves after one warm-up")
    parser.add_argument("--tokenizer", type=Path, default=Path("/mnt/models/dsv41-flash-exl3/tokenizer.json"))
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--sample-steady", action="store_true",
                        help="sample committed positions every 200 ms during all-client decode")
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--external", action="store_true",
                        help="vLLM-style OpenAI-compatible server (e.g. the vLLM recipe): require /tokenize to match "
                             "the frozen prompt digests, an idle server before each wave, zero preemptions and exactly "
                             "one length stop per client from Prometheus /metrics; record per-source prefix reuse, "
                             "DSpark acceptance, usage prompt sizes and cross-wave output identity")
    args = parser.parse_args()
    if args.external and args.sample_steady:
        parser.error("--sample-steady needs the native /metrics endpoint")
    if args.rounds < 1 or args.output < 2 or args.chunk_size < 1:
        parser.error("need positive rounds and chunk size, and at least two output tokens")
    key, _ = api_keys(False)
    frozen = json.loads(args.histories.read_text())
    prompts, proofs = prepare(frozen, args.workload, args.clients, args.output, args.base, key,
                              load_tokenizer(args.tokenizer), args.external)
    expected_reuse = sum((size - 1) // args.chunk_size * args.chunk_size for _, _, size in prompts)
    stream_args = SimpleNamespace(base=args.base, output=args.output, litellm=None, save_histories=None)
    identities, rates, wall_rates = None, [], []
    ext_records = []
    for wave in range(args.rounds + 1):
        gate = threading.Barrier(args.clients)
        if args.external:
            identities = identities if identities is not None else []
            ext_records.append(ext_wave(args, key, prompts, stream_args, gate, wave, identities, rates, wall_rates,
                                        expected_reuse))
            continue
        before = query(args.base, "/metrics", key)
        if before["logical_active"]:
            raise RuntimeError("another request is active")
        start = monotonic()
        with ThreadPoolExecutor(args.clients) as pool:
            futures = [pool.submit(stream, stream_args, key, msg, receipts, gate, i)
                       for i, (msg, receipts, _) in enumerate(prompts)]
            steady = (sample_resident_decode(futures, args.base, key, args.clients, before["requests_started"])
                      if args.sample_steady else None)
            rows = [future.result() for future in futures]
        after = query(args.base, "/metrics", key)
        deadline = monotonic() + 3
        while after["logical_active"] and monotonic() < deadline:
            sleep(0.01)
            after = query(args.base, "/metrics", key)
        hashes = [row["sha256"] for row in rows]
        valid = all(row["exact"] and row["prompt"] == spec[2] and row["output"] == args.output
                    and row["finish"] == "length" for row, spec in zip(rows, prompts, strict=True))
        delta = {k: after[k] - before[k] for k in ("requests_started", "prefix_reused_tokens",
                 "multi_target_passes", "six_target_passes", "rotations")}
        overlap = min(r["last"] for r in rows) - max(r["first"] for r in rows)
        if (not valid or after["logical_active"] or delta["requests_started"] != args.clients
                or len({r["stream_id"] for r in rows}) != args.clients or delta["rotations"]
                or (identities is not None and hashes != identities) or overlap <= 0
                or (wave and delta["prefix_reused_tokens"] != expected_reuse)
                or (args.clients > 1 and delta["multi_target_passes"] <= 0)
                or (args.clients == 6 and delta["six_target_passes"] <= 0)):
            raise RuntimeError(f"invalid wave {wave}: {valid=}, {overlap=}, {delta=}, {hashes=}")
        identities = hashes
        first_spread = max(r["first"] for r in rows) - min(r["first"] for r in rows)
        span = max(r["last"] for r in rows) - min(r["first"] for r in rows)
        elapsed = max(r["end"] for r in rows) - start
        rate = sum(r["output"]-1 for r in rows) / span
        wall_rate = args.clients * args.output / elapsed
        if wave:
            rates.append(rate)
            wall_rates.append(wall_rate)
        for row in rows:
            for k in ("first", "last", "end"):
                row[k+"_s"] = row.pop(k) - start
        print(json.dumps(dict(wave=wave, warmup=not wave, aggregate_decode_tok_s=rate,
              wall_tok_s=wall_rate, seconds=elapsed, resident_decode=steady, first_response_spread_s=first_spread, decode_span_s=span, overlap_s=overlap, delta=delta, rows=rows)), flush=True)
    summary = dict(clients=args.clients, workload=args.workload, output=args.output,
          external=args.external, seed=frozen["seed"], prompts=proofs, expected_reused_tokens=expected_reuse, chunk_size=args.chunk_size,
          measured_waves=len(rates), median_decode_tok_s=median(rates), median_wall_tok_s=median(wall_rates))
    if args.external:
        summary.update(ext_summary(ext_records))
    print(json.dumps(summary))


def ext_wave(args, key, prompts, stream_args, gate, wave, identities, rates, wall_rates, expected_reuse):
    """One wave against a vLLM-style server: same clients, timing and output checks as the native path,
    plus Prometheus idle, preemption and finish-reason checks. Output identity is recorded, not required."""
    before, error = prom_counters(args.base, key)
    require_idle(before, error, wave)
    start = monotonic()
    with ThreadPoolExecutor(args.clients) as pool:
        futures = [pool.submit(stream, stream_args, key, msg, receipts, gate, i)
                   for i, (msg, receipts, _) in enumerate(prompts)]
        rows = [future.result() for future in futures]
    after, error = settle(args.base, key, before, args.clients)
    metrics, errors = wave_checks(before, after, error, args.clients, expected_reuse)
    valid = all(row["exact"] and row["output"] == args.output and row["finish"] == "length" for row in rows)
    overlap = min(r["last"] for r in rows) - max(r["first"] for r in rows)
    # A cold warm-up wave may prefill the prompts one after another (vLLM serialises 404k prefills), so
    # the first client can finish before the last one starts; overlap is enforced on measured waves only.
    if not valid or (wave and overlap <= 0) or len({r["stream_id"] for r in rows}) != args.clients:
        errors.insert(0, f"{valid=}, {overlap=}, {[r['finish'] for r in rows]}")
    hashes = [row["sha256"] for row in rows]
    first_spread = max(r["first"] for r in rows) - min(r["first"] for r in rows)
    span = max(r["last"] for r in rows) - min(r["first"] for r in rows)
    elapsed = max(r["end"] for r in rows) - start
    rate = sum(r["output"]-1 for r in rows) / span
    wall_rate = args.clients * args.output / elapsed
    prompt_sizes = [dict(local=spec[2], served=row["prompt"]) for row, spec in zip(rows, prompts, strict=True)]
    prompt_match = [p["local"] == p["served"] for p in prompt_sizes]
    hash_match = None if not identities else [a == b for a, b in zip(hashes, identities, strict=True)]
    identities[:] = hashes
    for row in rows:
        for k in ("first", "last", "end"):
            row[k+"_s"] = row.pop(k) - start
    record = dict(wave=wave, warmup=not wave, aggregate_decode_tok_s=rate, wall_tok_s=wall_rate,
                  seconds=elapsed, first_response_spread_s=first_spread, decode_span_s=span, overlap_s=overlap,
                  prompt_sizes=prompt_sizes, prompt_size_match=prompt_match, hashes_match_previous_wave=hash_match,
                  **metrics, errors=errors, rows=rows)
    print(json.dumps(record), flush=True)
    if errors:
        raise RuntimeError(f"invalid wave {wave}: " + "; ".join(errors))
    if wave:
        rates.append(rate)
        wall_rates.append(wall_rate)
    return record


def ext_summary(records):
    """External-only summary fields (the native summary keeps its exact shape)."""
    def per_wave(field, *path):
        out = []
        for r in records:
            value = r[field]
            for step in path:
                value = None if value is None else value.get(step)
            out.append(value)
        return out
    return dict(
        all_prompt_sizes_match=all(all(r["prompt_size_match"]) for r in records),
        hash_matches_previous_wave=[None if r["hashes_match_previous_wave"] is None
                                    else sum(r["hashes_match_previous_wave"]) for r in records],
        prompt_tokens_by_source=per_wave("prefix", "prompt_tokens_by_source"),
        reused_tokens=per_wave("prefix", "reused_tokens"),
        reused_matches_expected=per_wave("prefix", "reused_matches_expected"),
        dspark_accepted_per_draft=per_wave("dspark", "accepted_per_draft"),
        dspark_acceptance_rate=per_wave("dspark", "acceptance_rate"))


if __name__ == "__main__":
    main()
