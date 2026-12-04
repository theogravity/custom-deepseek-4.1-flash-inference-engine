# Round 60 production profile

On December 3, 2026, the operator chose bounded mixed-prefill turns to shorten interruptions in visible answers. The decision accepts **5.09–5.67% longer time from the warm stream’s trigger to the last cold `[DONE]`** with five simultaneous cold peers. The diagnostic's allowance was 3%. [Round 60 native comparison](visible-answer-round60.md)

| Identity or setting | Value |
|---|---|
| Serving image alias | `ds4-flash-rs:tp2-round60-20261203` |
| Measured image ID | `sha256:f66ac83077574eecd797a08793f8e6428e50724587e3147112ae0a3464b7af28` |
| Executable SHA-256 | `60b1eafa1603cab9c9c4164243209bc65a8ef7cb9520c6360849ca6bfddc3ad6` |
| Runtime source encoded in the OCI label | `2a4f179d064a037b8c1adbbbe80a0730e261945b` |
| Scheduler setting | `DS4_MIXED_PREFILL_TURNS=1` |
| Base profile | Plain scratch, 1 GiB expert headroom and 80 GiB expert cache per GPU, allocate first, six resident sessions on host GPUs 1 and 2 |
| Round 43 rollback image | `ds4-flash-rs:tp2-round43-20261202` |

The Round 59 one-peer diagnostic passed on 36 fresh boots. Its one-sided 95% lower bound for the enabled / disabled warm-stream rate was 0.976262 against the 0.970000 floor. The Round 60 native comparison ran 18 fresh boots and showed the following median longest visible pauses in off / on / off order. [Round 59 diagnostic and receipt](one-peer-round59.md)

| Cold peers | Median longest visible pause | Diagnostic verdict |
|---:|---|---|
| Three | 3.874 / **1.314** / 3.884 s | Three of three triplicates passed |
| Five | 6.446 / **1.317** / 6.447 s | All three triplicates missed the allowance for last cold completion |

The latency comparison above measures the native SSE stream. On the live Pi coding task, the disabled control passed both held-out Go tests. The enabled arm reached 222 MiB free on GPU 1 and tripped the 256 MiB guard before any cold peer arrived or any bounded mixed turn ran. The paired Pi latency comparison remains incomplete. [Live Pi results](visible-pi-round60.md)

The nine-boot release brackets and ten-boot candidate suite were not run for this selection. The Round 43 quality, capacity and throughput checks describe the earlier image. [Native results](../results/agents/round60-visible-answer.json) · [Round 43 release results](../results/decode/round43-release.json) · [Research queue](../../TODO.md)

## Deployment verification

Production and `ds4-flash-rs:latest` resolve to the measured image in the table above. The first pair of smoke checks returned `4` on both routes but recorded only one new engine admission. Fresh requests through the authenticated native endpoint and LiteLLM then each returned `4` and incremented the engine admission count by one. The service was healthy with zero restarts and zero new GPU Xids during verification. [Deployment receipt](../results/agents/round60-production-cutover.json)
