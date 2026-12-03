# Round 62. Where padded and cold checkpoints still differ

Round 55 recovered the cold tool choice on one exchange by padding two layer 2 compressor projections to the eventual 1,792-row shape. Its first 64 compressed pairs matched the cold run. Extending that comparison to the producer's entire 1,600-token prefix shows agreement through pair 111. Pair 112, from input rows 224–225, is the first remaining difference in both packed values and index records. At the end of the restored continuation, a separate difference is already present in the saved layer 1 sliding window. [Original shape experiment](prefill-parity-round55.md)

| Layer 2 region in the 1,600-token producer | Natural producer vs full cold | Padded producer vs full cold |
|---|---:|---:|
| Packed value records differing out of 800 | 421 | 417 |
| First differing value record, zero-based | 25 | 112 |
| Packed index records differing out of 800 | 421 | 418 |
| First differing index record, zero-based | 35 | 112 |

At the restored 1,792-token snapshot, padding changed eight of the 800 common value records. Four then matched cold (pairs 25, 35, 111 and 289). Padding changed seven common index records, three of which then matched cold (35, 55 and 280). Every record that originally matched cold still matched. The 96 new pairs were byte-identical between restores in both fields, and every one differed from cold.

The 1,792-token target snapshot also stores one 127-row window per layer. These windows cover input rows 1,665–1,791. Both natural and padded restores reproduced all 127 cold layer 0 rows. They also agreed with each other on the layer 1 window, where 44 rows differed from cold, starting at input 1,670, with 4,649 differing bytes in that layer. Every window row differed from cold at layers 2–39. The counts describe serialized state. The kernel or upstream operation responsible for any given difference still needs attribution.

The comparison authenticated all ten target files from the five geometry boots against the published Round 55 receipt. Both untreated restores agreed on their payloads. The two cold controls agreed on their 1,792-token payload. For unequal positions, the comparison uses only the overlapping compressed records. For equal positions it also compares the chronological windows. The recorded row offsets and file boundaries follow the serializer used by those boots. [Receipt](../results/agents/round55-prefill-parity.json) · [Target layout](../../src/attention_snapshot.rs) · [Per-layer counts](../results/agents/round62-cold-prefix-rows.json)

Reproduce from the engine checkout with Python 3.11+ and NumPy, using the retained private Round 55 archive.

```sh
/usr/bin/python3 benchmarks/harness/analysis/round55_shape_rows.py \
  benchmarks/results/agents/round55-prefill-parity.json \
  ~/.cache/ds4-flash-rs/profiles/round55-prefill-parity-20261203
```

For the next device trace, capture the incoming layer 2 residual and prepared compressor input around rows 224–225, and the input and output of the layer 1 window projection around row 1,670. Compare these to the same rows in a full cold run, recording GEMM dimensions and selected kernels at each continuation length. This offline analysis used saved bytes and produced no new latency or throughput measurement.

### Round 63 fixture selection

Re-rendering ordinary `flags.go` request sequences 1, 4 and 7 with the archived engine renderer and model tokenizer reproduced the saved token IDs and native prompt usage for all three. Their lengths are 1,648, 1,839 and 2,576 tokens. Each longer prompt contains its entire predecessor as an exact token prefix. This gives the device comparison two genuine continuations of the same coding exchange. The fixture receipt records the input hashes and token counts. [Round 63 fixtures](../results/agents/round63-prefix-fixtures.json)
