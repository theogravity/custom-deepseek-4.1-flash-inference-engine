# Round 60. Visible pauses in a live Pi coding task

The scheduler-disabled control completed a graded `flags.go` edit under load. The enabled run stopped during the edit’s sixth model request when host GPU 1 crossed the 256 MiB free-memory guard. The five cold peers had yet to arrive. The closing control was skipped, leaving the live Pi latency comparison incomplete. The separate 18-boot native comparison measured visible pauses with both scheduler settings. [Native results](visible-answer-round60.md) · [Pi measurements](../results/agents/round60-visible-pi.json)

## Completed control

Pi 1.4.0 made ten model requests at high reasoning effort. Nine turns ended in tool calls and emitted zero visible-text updates. The final answer emitted 181 visible updates. After the relay flushed update 32, five fresh 24,640-token prompts arrived. A sample showed all five cold requests prefilling while the final answer was decoding. The five responses matched their frozen reference outputs and restored zero prefix tokens. Both held-out Go tests passed. Pi finished the task in 103.264 s.

| Scheduler disabled | Seconds |
|---|---:|
| Longest visible pause through the last cold client’s first output | 6.516 |
| Longest visible pause through the last cold client’s completion | 6.516 |
| Slowest cold client’s time to first output | 13.495 |
| From visible update 32 to last cold completion | 13.855 |
| From visible update 32 to final answer completion | 14.569 |

Both cold windows had complete visible coverage at the relay’s socket flush boundary. Only the final answer overlapped the arrivals. Per-turn counts and timings for reasoning, visible text and tool updates are in the [measurement packet](../results/agents/round60-visible-pi.json).

## Enabled run and recovery

At 00:12:53.794 UTC on December 4, 68.683 s into the workload, the guard sampled **222 MiB free on host GPU 1** and 1,298 MiB on GPU 2. The preceding sample, 2.09 s earlier, had 1,038 MiB free on GPU 1. The guard terminated the benchmark client. The server accepted six Pi requests, with at most one active, zero bounded mixed turns and zero deferred prefill steps. It emitted five complete tool-call responses and only the role frame of the sixth response. No visible answer text or cold request was observed, and the enabled task has no grade.

The two arms had an identical first request body and matching output fingerprints for that request. Subsequent request bodies differed. Comparing the completed responses by turn, turns 2 and 3 had matching reasoning, visible text, parsed tools, usage and finish. Turns 4 and 5 differed in reasoning, tools and usage. This divergence preceded any mixed scheduling intervention. The fingerprint reader used in the research checkout is available with `git show 70005a0:benchmarks/pi-edit/replay_pressure.py`.

The stopped arm recorded the server running with zero restarts. Its final container exit code was zero after cleanup. The archived server log records six pooled-scratch allocation failures on logical GPU 0 during request five. The engine evicted expert slots for each retry, and the request completed. The server and kernel logs contain no fatal CUDA fault or Xid. Both attempted boots restored the original Round 43 service with its settings intact and passed native and proxy checks. The allocation responsible for the dip and the enabled scheduler’s effect on live Pi latency remain undetermined.

The private archive manifest has SHA-256 `cd6b7051b0187a84bffcd9a57e3192eca0d98c8632bd617fa11966cb290b9c24`. Offline replay with method `931dc10662f47e7bcb6e19c30aa764251f0c939ae6844d219059c422ecd12802` reproduced the public measurement bytes with SHA-256 `9bc0d5e84d71a74476c9fb469f88d53b9733cf3a65b28dac08343f7e35d30f59`.
