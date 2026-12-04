# Inference experiments

These three investigations are ordered by priority. The [experiment ledger](benchmarks/experiment-ledger.md) records past runs and checkpoint decisions.

## 1. Measure stalls while the user can read the answer

With five simultaneous cold prompts, Round 58 cut the warm edit’s median longest reasoning pause from 6.44 s to 1.31 s. Its first visible answer text arrived at 17.080 / 17.066 / 17.084 s with the scheduler off / on / off. In all 27 loaded runs, the cold requests finished before the warm edit emitted any visible text. [Round 58 phase measurements](benchmarks/reports/mixed-prefill-round58.md#reasoning-and-visible-answer-timing) · [DGX Pi metrics](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/benchmarks/pi-coding-bench/src/metrics.ts)

Round 60 released cold peers at the warm edit’s 32nd visible delta. Median longest pauses on native SSE fell from about 3.88 s to 1.31 s with three peers and from 6.45 s to 1.32 s with five. All three three-peer triplicates passed. At five peers, last cold completion took 5.09–5.67% longer across all three triplicates, exceeding the 3% allowance. The operator chose the Round 60 profile with that measured cost. [Round 60 native results and Pi fixture audit](benchmarks/reports/visible-answer-round60.md) · [Production decision](benchmarks/reports/round60-production-profile.md)

The live Pi control passed both held-out Go tests and recorded a 6.516 s visible pause. The enabled run hit the 256 MiB guard at 222 MiB free before any cold arrival or bounded mixed turn. Trace the memory demand on that sixth Pi request before repeating the live comparison. Test whether grouping prefills with 1–128 input tokens left when a decoder is ready can recover the five-peer cold completion time while preserving the shorter visible pauses. [Live Pi measurements](benchmarks/reports/visible-pi-round60.md)

## 2. Check scratch-buffer lifetime across CUDA streams

Round 61 checked normal retirement, partial submission and stream teardown, and two cached generations with either device owning the buffer. All six CPU traces passed and four missing-dependency controls were detected. Next, trace actual scratch uses on the engine’s main, prompt-staging, peer-transfer and expert-upload streams. Include the Rust cache query and batch-release paths and check that the dependencies at each free or reuse cover its actual readers. [Round 61 host model and results](benchmarks/reports/scratch-lifetime-round61.md)

Compare the model against implementation traces before retesting async scratch under memory pressure. This targets the ownership bugs seen in Rounds 37–38. The allocation behind the later Round 47 virtual read is still unidentified. [Allocator history](benchmarks/experiment-ledger.md#rounds-34-to-42-memory-pressure-and-decode-trials) · [Round 48 peer-lifetime investigation](benchmarks/reports/peer-lifetime-round48.md) · [DGX trace-conformance tests](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/specs/README.md)

## 3. Trace the first numerical difference in cold-prefix reuse

Round 55 identified two shape-sensitive layer-2 BF16 compressor projections. Matching their physical dimensions recovered the greedy file read on one exchange, while all 104 target score vectors still differed. Our path calls `cublasGemmEx` with the default algorithm. The DGX team observed algorithm-selection variation in its own cuBLASLt tuning. [Round 55 numerical experiments](benchmarks/reports/prefill-parity-round55.md) · [DGX GEMM tuning history](https://github.com/tobi/dgx-station-autoresearch/blob/fe3c0b7d625ab0025fafd5605436370d9e29d5f4/docs/knowledge/autoresearch-history.md)

Round 62 found the first remaining difference in padded layer 2 packed values and indices at pair 112 (input rows 224–225). The restored layer 1 window also differed from cold at input 1,670. Trace the inputs and outputs around those rows at several continuation lengths, recording the physical GEMM shapes and selected kernels. Compare the common rows, packed checkpoint bytes and downstream scores against full cold runs. If a difference follows kernel selection, test a producer rule that works before the continuation length is known. Replay both frozen cohorts and measure tool-choice parity and cold latency before considering a checkpoint. [Full-prefix comparison](benchmarks/reports/cold-prefix-rows-round62.md)
