# Round 55. Why the earlier prefix changed the tool call

On the frozen two-turn `flags.go` exchange, splitting prefill in memory reproduced the tool change with zero restored tokens. Layer 2’s two BF16 compressor projections produced different values for identical early inputs at 1,600 and 1,792 rows. Two differences survived packing among the first 64 compressed KV rows. The affected queries selected exactly the same compressed positions. The first generated-token difference came at token 75. Both paths agreed on the first 74 tokens.

## Isolating the split

Each trial used a fresh server and an empty private prefix cache. The client sent the original 1,648-token request, consumed its entire stream, then sent the same frozen 1,839-token continuation. Peak concurrency was one. The single-client endpoint, plain allocator, 4 GiB expert headroom, 256 MiB scratch preflight cutoff, 512 MiB scratch recovery margin and 10 s native prefix wait matched the round 54 isolated comparison. Both requests bypassed the native wait. Round 43 uses 1 GiB headroom in production.

| Consumer execution | Positions computed before the 1,792 snapshot | Restored input tokens | Generated tokens | Third tool action |
|---|---|---:|---:|---|
| Cold before | 0–1,792 in one pass | 0 | 104 | Direct file read |
| In-memory split | 0–1,600, then 1,600–1,792 | 0 | 110 | Shell file read and Go version query |
| Restored split | 1,600–1,792 after loading the earlier snapshot | 1,600 | 110 | Shell file read and Go version query |
| Cold after | 0–1,792 in one pass | 0 | 104 | Direct file read |

All four consumers saved at 1,792 and finished prefill with 47 rows. The memory-only consumer neither looked up nor saved a checkpoint at its 1,600-row compute boundary. The target and drafter payloads at 1,792 reproduced their respective round 54 control or discovery hashes. The two cold boots matched every one of their 104 full-vocabulary target score hashes. The in-memory and restored splits matched every one of their 110. At output index 74 (token 75), cold and split reversed the same top two token IDs. The cold scores tied, the split lead was 0.25, and both target verification calls scored this choice in row 6. The full score vector had already differed at the first generated token. Score comparisons stop when input histories diverge. [Round 54 trace-off latency and output comparisons](prefix-discovery-round54.md)

## Locating the surviving numerical difference

For the first 128 common input rows, layer 0’s attention projections and router agreed. Two shared-expert projections differed at 10 and 21 scalar positions, but their projected output and the layer’s residual matched exactly. The layer 1 residual also agreed. The first measured difference at a layer output appeared after layer 2 attention on input 71 (zero-based).

Layer 2’s prepared input, query and ordinary window projections all matched. Its two compressor projections used BF16 weights with FP32 outputs. In the cold control the projected values differed at 63,016 of 65,536 scalar positions for `compressor.wkv` and 64,169 for `compressor.wgate` across physical batch sizes. Of 32,768 pooled scalars, 31,745 differed. After normalization 15 scalars differed. Two E4M3 value codes differed after packing. Rotary values and KV scale exponents matched. Five packed index bytes also differed. The trace matched the newly saved checkpoint bytes field by field across all 64 sampled pairs. Each sampled query selected every causally visible pair in order, with every remaining slot masked. Query 71 selected pairs 0 through 35 and 476 masked slots.

| Compressed pair | Lane | First input that can see the pair | Value from 1,600 rows | Value from 1,792 rows |
|---|---:|---:|---:|---:|
| 25 | 365 | 51 | 0.0000762939453125 | 0.00008392333984375 |
| 35 | 295 | 71 | −0.5 | −0.5625 |

## Changing the two compressor projections

We intervened on just layer 2’s `compressor.wkv` and `compressor.wgate`. Wide prompt calls used the existing fixed-reduction BF16 kernel. The indexer and all other layers kept the usual dispatch. On the first 128 input rows, all 30 measured layer 2 stages agreed, including packed values, packed index keys and attention output. The layer’s two residual samples also agreed. Both untreated cold controls reproduced every original cold target score and all 104 tokens.

With the intervention, cold and restored consumers both emitted the 110-token shell response. Their full target scores still differed on all 110 positions. The change removed the observed difference through the sampled part of layer 2 and changed the original cold tool choice. It did not establish equality of the full target state.

## Matching the original cold matrix shape

A second intervention kept the standard wide BF16 cuBLAS dispatch. It changed only the physical shape and placement of the two compressor calls on this captured exchange. The producer's 1,600 activation rows occupied positions 0–1,599 in a zero-padded 1,792-row matrix. The restored consumer's 192 new rows occupied positions 1,600–1,791 in that same shape. Only the real rows were passed to pooling and cache updates. The indexer and final 47/48-row tails kept their natural dispatch. The audited GEMM descriptor for the two padded projections was M=512, N=1,792, K=5,120, with leading dimensions 5,120 / 5,120 / 512.

The padded producer matched the original cold consumer at all 30 sampled layer 2 stages on their common inputs. The packed KV and index bytes for the first 64 pairs also matched. With discovery active, the padded restore recovered the original 104-token response, including the direct file read. This shows the two compressor operations were sufficient to flip the tool choice in this exchange. Full target scores and checkpoint payloads still differed. Matching the sampled layer 2 state and the emitted response therefore does not certify bit-identical inference.

This intervention used the recorded next request to choose its physical matrix size. In serving, the producer saves its prefix before that next tool result exists. The original 1,792 shape cannot in general be inferred from the producer at that time. The fixed-size diagnostic is confined to the experimental branch.

Two fresh untreated restore controls bracketed the padded restore. Both reproduced the original split's 110 tokens and all 110 target score hashes. Untreated and padded cold controls each reproduced the original cold continuation's 104 target score hashes and its 1,792-row target and drafter payloads. For the 1,648-token producer, padding preserved all 67 output tokens and changed the first score vector, the only one recorded for that producer. The padded restored continuation matched every cold output token while all 104 score vectors and both whole payloads at 1,792 differed.

## Scope and reproduction

Thirteen measured fresh boots completed across the three experiments (4 / 4 / 5). A fourteenth attempt stopped at startup when the GPU ownership check saw a second process on host GPU 1. It sent zero benchmark requests. The owner had exited before the repeat. Each attempt restored the original healthy Round 43 container and verified native and LiteLLM inference, with zero recorded kernel Xids. The experiment introduced synchronous diagnostic reads. Use the trace-off latency measurements from round 54 for performance comparisons.

| Experiment | Engine source | Experimental Docker image ID prefix |
|---|---|---|
| In-memory split and score trace | `026d3dc` | `8b95de6dd886` |
| Two fixed-reduction compressor projections | `21a02ec` | `c5b4c90f25b5` |
| Recorded cold matrix geometry | `1002a18` | `13ed3e16cae7` |

The public packet records the full image, binary and revision pins, physical prefill steps, output comparisons, selected state digests and the excluded boot. The private workstation archive is `~/.cache/ds4-flash-rs/profiles/round55-prefill-parity-20261203/`. Run `python3 -B suite3.py` there to reconstruct the public packet using the verified stored bytes. Foreground discovery remains off. Round 43 remains the qualified checkpoint. [Numerical receipts](../results/agents/round55-prefill-parity.json)
