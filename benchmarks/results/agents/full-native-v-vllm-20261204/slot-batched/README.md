# Stream-fenced slot follow-up measurements

Candidate image: `ds4-flash-rs:slot-batched-fence-20261204`, with `DS4_ASYNC_TRANSIENTS=0`, `DS4_FREE_ALL_DEVICES=1`, `DS4_SLOT_ASYNC_ALLOC=1`, and `DS4_TP2_ASYNC_PEER=0`. It was run on the same two RTX PRO 6000 GPUs as the vLLM comparison in the parent directory. The benchmark arms were sequential, not interleaved.

After validation, the same source was rebuilt as `ds4-flash-rs:slot-batched-fence-20261204-final` (`sha256:946ebde12f2fe12ed2493184a7bb854456508e9cd6e764e4446505807670f886`). That rebuild includes an error-path cleanup improvement; normal-path benchmark results above came from the immediately preceding tag.

Use the `*-verified.jsonl` files for the final cold/warm prompt results. The first `cold-warm.jsonl` attempt mistakenly sent the exact same prompt to a cold-only validator; it correctly reported full prefix reuse but labeled the second row failed because that mode required zero reuse. The `prefill-*-warm.jsonl` attempts have the same validator mismatch. The harness now has `--expect-cache-hit`; the verified cold and warm requests each pass, and their response hashes match.

`slot-batched-400k.jsonl` records six 400k requests and two decode waves. `decode-c{1,4,6}.jsonl` are seven-wave short coding runs, with wave 0 as warm-up; `summarize_decode.py` summarizes the six measured waves. `needles-400k.jsonl` is from the preceding stream-fenced build before batching was wired into Rust eviction loops. It passed 5/5 retrievals; the batched 400k run then completed without errors or Xids.
