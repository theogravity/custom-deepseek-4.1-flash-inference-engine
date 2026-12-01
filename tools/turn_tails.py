"""Agent-turn tails: time to first token for N new tokens appended to a cached long prefix.

The prefix (random codes, as in cold_prefill.py) is sent once to populate the
prefix cache; each measured request is prefix + a distinct tail, so only the
tail is new. Works against any OpenAI-compatible server (no engine metrics).
"""
import argparse
import json
import random
import time
from statistics import median
from urllib.request import Request, urlopen

from six_streams import MODEL, api_keys

WORDS_PER_TOKEN = 1 / 3.16  # the random-code prompts tokenize at ~3.16 tokens per word


def codes(seed, n):
    rng = random.Random(seed)
    return [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}"
            for _ in range(n)]


def ask(base, key, prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    first, usage = None, {}
    start = time.perf_counter()
    with urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                d = choice["delta"]
                if first is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    first = time.perf_counter() - start
    return first, usage.get("prompt_tokens")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8001")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--prefix-tokens", type=int, default=100_000)
    p.add_argument("--tails", default="1000,2000,4000,8000,16000")
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    key, _ = api_keys(False)
    head = "Here is a list of codes. Reply with only the FIRST code, nothing else.\n"
    prefix = head + " ".join(codes(args.seed, int(args.prefix_tokens * WORDS_PER_TOKEN)))
    t, n = ask(args.base, key, prefix + "\n\nMore codes:\nzeta0")
    print(json.dumps(dict(kind="prime", prompt_tokens=n, ttft_s=t)), flush=True)
    for size in map(int, args.tails.split(",")):
        times = []
        for r in range(args.repeats):
            tail = " ".join(codes(args.seed * 1000 + size * 10 + r, int(size * WORDS_PER_TOKEN)))
            t, n = ask(args.base, key, prefix + "\n\nMore codes:\n" + tail)
            times.append(t)
            print(json.dumps(dict(kind="tail", tail_tokens=size, repeat=r, prompt_tokens=n, ttft_s=t)), flush=True)
        print(json.dumps(dict(kind="summary", tail_tokens=size, median_ttft_s=median(times))), flush=True)


if __name__ == "__main__":
    main()
