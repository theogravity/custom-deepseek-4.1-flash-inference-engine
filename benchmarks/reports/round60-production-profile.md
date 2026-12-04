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

The measured scope is the native SSE stream. The separately planned nine-boot release brackets and ten-boot candidate suite are outside the evidence for this decision. The Round 43 quality, capacity and throughput checks remain historical Round 43 results. Pi visible-answer follow-up and the possible change to group nearly finished cold prefills are tracked as research. [Native results](../results/agents/round60-visible-answer.json) · [Round 43 release results](../results/decode/round43-release.json) · [Research queue](../../TODO.md)
