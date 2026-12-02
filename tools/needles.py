"""Needle retrieval at long context: a passphrase hidden at several depths of a
random-code context must be repeated back (greedy). Exercises the decode-time
indexer (the answer tokens attend to the needle's compressed rows)."""
import argparse
import json
import random
import time
from urllib.request import Request, urlopen

from six_streams import MODEL, api_keys

WORDS = ("amber", "basil", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper",
         "kestrel", "lagoon", "meadow", "nectar", "orchid", "pepper", "quartz", "raven", "saffron", "tundra")


def ask(base, key, prompt, max_tokens=400):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0}
    req = Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(req, timeout=3600) as resp:
        out = json.load(resp)
    return out["choices"][0]["message"].get("content") or ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8001")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--words", type=int, default=32000)
    p.add_argument("--depths", default="0.05,0.3,0.5,0.7,0.95")
    p.add_argument("--max-tokens", type=int, default=400)
    args = p.parse_args()
    key, _ = api_keys(False)
    hits = 0
    depths = [float(d) for d in args.depths.split(",")]
    for i, depth in enumerate(depths):
        rng = random.Random(args.seed * 100 + i)
        codes = [f"{rng.choice(('alpha', 'beta', 'gamma', 'delta', 'omega', 'kappa'))}{rng.randint(0, 99999)}"
                 for _ in range(args.words)]
        secret = "-".join(rng.choice(WORDS) for _ in range(4)) + f"-{rng.randint(100, 999)}"
        at = int(depth * len(codes))
        text = " ".join(codes[:at]) + f"\nThe secret passphrase is {secret}.\n" + " ".join(codes[at:])
        prompt = ("Here is a list of codes with one hidden sentence.\n" + text +
                  "\n\nWhat is the secret passphrase? Reply with the passphrase only.")
        t = time.perf_counter()
        answer = ask(args.base, key, prompt, args.max_tokens)
        ok = secret in answer
        hits += ok
        print(json.dumps(dict(depth=depth, words=args.words, ok=ok, secret=secret, answer=answer.strip()[:80],
                              seconds=round(time.perf_counter() - t, 1))), flush=True)
    print(json.dumps(dict(kind="summary", words=args.words, hits=hits, of=len(depths))), flush=True)


if __name__ == "__main__":
    main()
