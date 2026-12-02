"""Concurrent decode at long context on any OpenAI-compatible server.

Phase 1 primes N distinct long contexts (random codes, as in cold_prefill.py)
with a one-token answer, so prefill and prefix caching happen first. Phase 2
sends the same contexts plus a long-generation instruction concurrently and
reports client wall time, aggregate decode throughput over the overlap of
the generations (time to first token excluded), and streamed output digests.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import time
from urllib.request import Request, urlopen

from six_streams import MODEL, api_keys


def context(seed, words):
    rng = random.Random(seed)
    codes = " ".join(f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}"
                     for _ in range(words))
    return "Here is a list of codes for later reference.\n" + codes + "\n\n"


def run(base, key, prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = time.perf_counter()
    first, last, usage = None, None, {}
    content, reasoning = hashlib.sha256(), hashlib.sha256()
    finish, done = None, False
    with urlopen(req, timeout=7200) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                d = choice["delta"]
                text = d.get("content") or ""
                thought = d.get("reasoning_content") or d.get("reasoning") or ""
                if text or thought:
                    now = time.perf_counter()
                    first = first if first is not None else now
                    last = now
                    content.update(text.encode())
                    reasoning.update(thought.encode())
                finish = choice.get("finish_reason") or finish
    if "completion_tokens" not in usage or "prompt_tokens" not in usage:
        raise ValueError("stream ended without token usage")
    return dict(start=start, first=first, last=last, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"], finish_reason=finish, done=done,
                content_sha256=content.hexdigest(), reasoning_sha256=reasoning.hexdigest())


def wave(base, key, prompts, max_tokens):
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        requests = [pool.submit(run, base, key, prompt, max_tokens) for prompt in prompts]
        return [request.result() for request in requests]


def outputs(results):
    return [{k: r[k] for k in ("finish_reason", "done", "content_sha256", "reasoning_sha256")}
            for r in results]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8001")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--clients", type=int, default=6)
    p.add_argument("--words", type=int, default=32000, help="context words per client (~3.16 tokens each)")
    p.add_argument("--max-tokens", type=int, default=800)
    p.add_argument("--waves", type=int, default=2)
    args = p.parse_args()
    key, _ = api_keys(False)
    contexts = [context(args.seed + i, args.words) for i in range(args.clients)]
    t = time.perf_counter()
    primed = wave(args.base, key, [c + "Reply with OK." for c in contexts], 1)
    print(json.dumps(dict(kind="prime", seconds=time.perf_counter() - t,
                          outputs=outputs(primed),
                          prompt_tokens=[r["prompt_tokens"] for r in primed])), flush=True)
    topics = ["compilers", "operating systems", "databases", "networks", "graphics", "type systems", "garbage collection"]
    for w in range(args.waves):
        prompts = [c + f"Ignore the codes. Write a detailed technical essay of about 600 words on {topics[(i + w) % len(topics)]}."
                   for i, c in enumerate(contexts)]
        start = time.perf_counter()
        res = wave(args.base, key, prompts, args.max_tokens)
        elapsed = time.perf_counter() - start
        if any(r["first"] is None or r["last"] <= r["first"] for r in res):
            raise ValueError("decode throughput requires at least two timed output events per client")
        firsts = [r["first"] for r in res]
        lasts = [r["last"] for r in res]
        tokens = sum(r["completion_tokens"] for r in res)
        overlap = max(lasts) - max(firsts)
        # Tokens generated after the last stream started, over that window.
        per = [r["completion_tokens"] / (r["last"] - r["first"]) for r in res]
        agg_window = sum(r["completion_tokens"] * max(0.0, (r["last"] - max(firsts))) / (r["last"] - r["first"])
                         for r in res) / overlap if overlap > 0 else None
        print(json.dumps(dict(kind="wave", wave=w, seconds=elapsed, completion_tokens=tokens,
                              outputs=outputs(res),
                              ttft_s=[round(r["first"] - r["start"], 2) for r in res],
                              per_stream_tok_s=[round(x, 1) for x in per],
                              aggregate_tok_s=round(agg_window, 1) if agg_window else None,
                              prompt_tokens=[r["prompt_tokens"] for r in res])), flush=True)


if __name__ == "__main__":
    main()
