#!/usr/bin/env python3
"""Time six long prompts and the first coding requests after an expert-placement change."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from long_ctx_decode import context, wave
from six_streams import MODEL, query

ENGINE = Path(__file__).resolve().parents[1]
ENGINE_REV = "61e43d7f008d806f06174e57103d23e148aac0ff"
SETUP_REV = "d36fc683e06b688275d9b4b101a0fa7dd9914b3d"
TOPICS = (
    "how tree rings record a drought",
    "how canal locks lift a ship",
    "how acoustic instrument makers control timbre",
    "how heat pumps work through a cold winter",
    "how astronomers combine multiple radio telescopes",
    "how a mechanical watch keeps time",
    "how early photographic plates recorded light",
)


def repository_tasks(setup):
    return (
        (setup, SETUP_REV, "model-cli/internal/config/config.go", "ExpandHome"),
        (setup, SETUP_REV, "model-cli/internal/selfupdate/selfupdate.go", "isGoRunPath"),
        (setup, SETUP_REV, "model-cli/internal/compose/compose.go", "getCommandLines"),
        (ENGINE, ENGINE_REV, "src/attention_snapshot.rs", "source_lengths"),
        (ENGINE, ENGINE_REV, "src/prefix.rs", "hex"),
        (ENGINE, ENGINE_REV, "src/prompt_lookup.rs", "propose"),
    )


def repository_prompts(setup):
    prompts = []
    for repo, revision, path, function in repository_tasks(setup):
        source = subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"], text=True)
        prompts.append(
            f"Write two regression tests for {function} in {path}. "
            "Use the language and conventions of this file. Include ordinary and boundary cases. "
            "Return the test code.\n\n" + source
        )
    return prompts


def visible_code_wave(base, key, setup):
    """Capture the completed code and terminal status for six non-reasoning requests."""
    inputs = list(zip(repository_tasks(setup), repository_prompts(setup)))
    barrier = Barrier(len(inputs))

    def request(item):
        (_, _, path, function), prompt = item
        text = "Return only compilable unit test source, without explanation or markdown fences.\n" + prompt
        body = dict(model=MODEL, messages=[{"role": "user", "content": text}],
                    max_tokens=3072, reasoning_effort="none", temperature=0)
        barrier.wait(timeout=30)
        start = time.monotonic()
        result = query(base, "/v1/chat/completions", key, body)
        elapsed = time.monotonic() - start
        choice = result["choices"][0]
        msg = choice["message"]
        answer = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        go = path.endswith(".go")
        return dict(target=function, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    content_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                    reasoning_sha256=hashlib.sha256(reasoning.encode()).hexdigest(),
                    nonblank=bool(answer.strip()), visible_bytes=len(answer.encode()), reasoning_bytes=len(reasoning.encode()),
                    function_mentioned=function in answer, test_syntax=("func Test" if go else "#[test]") in answer,
                    finish=choice["finish_reason"], usage=result["usage"], seconds=elapsed)

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        results = list(pool.map(request, inputs))
    complete = all(r["nonblank"] and r["finish"] == "stop" and r["reasoning_bytes"] == 0
                   and r["function_mentioned"] and r["test_syntax"] for r in results)
    return dict(phase="visible_code", seconds=time.monotonic() - start, all_visible_complete=complete, outputs=results)


def measure(base, key, phase, number, prompts, limit):
    digests = [hashlib.sha256(prompt.encode()).hexdigest() for prompt in prompts]
    started = time.monotonic()
    rows = wave(base, key, prompts, limit)
    seconds = time.monotonic() - started
    if not all(row["done"] and row["finish_reason"] in ("stop", "length")
               and 0 < row["completion_tokens"] <= limit and row["first"] is not None for row in rows):
        raise ValueError(f"incomplete response in {phase} wave {number}")
    if phase in ("prime", "essay") and not all(395_000 <= row["prompt_tokens"] <= 405_000 for row in rows):
        raise ValueError("unexpected long-context token count")
    outputs = [{
        "prompt_sha256": digest,
        **{field: row[field] for field in (
            "prompt_tokens", "completion_tokens", "content_sha256", "reasoning_sha256", "finish_reason", "done"
        )},
    } for digest, row in zip(digests, rows)]
    record = dict(phase=phase, wave=number, seconds=seconds, outputs=outputs,
                  ttft_s=[row["first"] - row["start"] for row in rows],
                  client_last_output_s=[row["last"] - row["start"] for row in rows])
    if phase != "prime":
        first = max(row["first"] for row in rows)
        last = max(row["last"] for row in rows)
        record["common_overlap_s"] = max(0.0, min(row["last"] for row in rows) - first)
        record["aggregate_tok_s"] = None
        if record["common_overlap_s"] > 0:
            # Same concurrent-decode window as tools/long_ctx_decode.py.
            tokens = sum(row["completion_tokens"] * (row["last"] - first) / (row["last"] - row["first"])
                         for row in rows)
            record["aggregate_tok_s"] = tokens / (last - first)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--setup-repo", type=Path, default=ENGINE.parent, help="checkout of the llm setup repository")
    parser.add_argument("--seed", type=int, default=441203)
    parser.add_argument("--visible-code-only", action="store_true",
                        help="run the separate six-client check with reasoning disabled and a 3,072-token budget")
    args = parser.parse_args()
    key = os.environ.get("DSV41_API_KEY") or os.environ["API_KEY"]
    if args.visible_code_only:
        result = visible_code_wave(args.base, key, args.setup_repo)
        print(json.dumps(result), flush=True)
        if not result["all_visible_complete"]:
            raise SystemExit(1)
        return
    coding = repository_prompts(args.setup_repo)
    contexts = [context(args.seed + i, 127000) for i in range(6)]
    measure(args.base, key, "prime", 0, [c + "Reply with OK." for c in contexts], 1)
    for w in range(6):
        essays = [c + f"Ignore the codes. Write a detailed essay of about 600 words on {TOPICS[(i+w) % len(TOPICS)]}."
                  for i, c in enumerate(contexts)]
        measure(args.base, key, "essay", w, essays, 800)
    measure(args.base, key, "repository_edits", 0, coding, 768)


if __name__ == "__main__":
    main()
