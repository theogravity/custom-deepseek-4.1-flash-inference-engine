# Design note: tree speculation for the DSpark drafter (2026-11-30, not started)

## Today

`propose_many` runs the three MTP stages (`mtp.{0,1,2}`) on noise-seeded rows and returns one
chain of `width` tokens per session (K = 7 for the code drafter; 5 and 10 measured no better).
The chain is written into `session.ids[pos+1..]`, the target verifies it as a causal continuation
(`begin_verify(pos, batch)`: tentative rows occupy positions pos..pos+batch in the window ring),
and `verify_proposals` accepts the longest matching prefix. Six clients at ~30 verify rows per
step accept ~3.4 tokens per round; the step costs ~40 ms, of which ~22 ms is expert weight reads
(~150 distinct experts × 12.7 MB per layer) and ~20 % is the owner/peer alternation.

## What a tree changes

A tree keeps the top-2 (or top-k) draft tokens at the first one or two depths and verifies all
branches in one target pass. C2T measured an MTP-style head at τ = 2.12 accepted tokens per round
with chains against 3.86 with EAGLE-2-style dynamic trees. Required changes:

1. **Drafter**: emit the MTP head's top-k per depth instead of the argmax; build a small tree
   (e.g. 2 branches at depth 1, 2 at depth 2, chains below) — ~12–16 nodes for today's 7-row budget.
2. **Verification batch**: rows are tree nodes, not positions. Each node needs its ancestor set as
   an attention mask over the tentative rows; committed positions (< pos) stay fully visible, the
   sparse/indexer part is unaffected (it only sees committed keys). In `attention_fast.cuh` the
   window validity is `p >= first && p < first + nwindow` (strictly causal by row); it becomes a
   per-row 16-bit ancestor mask over the tentative rows plus the committed window.
3. **Window ring**: tentative rows are stored per node (a node per ring slot); on acceptance the
   accepted path's node rows are compacted into positions pos+1.. (≤ 16 KV rows × 584 B per layer).
4. **Acceptance**: walk the tree from the root taking the branch whose token the target sampled;
   the accepted path is the committed prefix, the target's sample at the leaf is the bonus token.
5. **MoE**: nothing changes (rows are rows).

## Where it pays, from the profile

Extra verify rows are only free while the step is latency-bound. At one or two clients the expert
pass touches ~40 distinct experts for 7 rows; doubling the rows roughly doubles the touched
experts but the step is dominated by fixed per-layer latency, so +40 % tokens per step is close to
+40 % throughput (260 → ~350 tok/s at one client). At six clients the step is already weight-
bandwidth-bound (~150 distinct experts per layer); a 2x row count touches ~250 experts, so
+40 % tokens per step against +60 % weight reads is a wash or a loss. The tree therefore belongs
behind a width/branching schedule keyed to the active session count (the existing confidence
scheduler is the natural place), with trees at ≤ 3 sessions and chains above.

## Effort and risk

Three to five days: drafter top-k output and tree layout, the ancestor-mask variant of the window
validity in the decode attention kernels (and the flash prefill path is untouched), ring
compaction on commit, the acceptance walk, gates (needles, GSM8K/HumanEval, C1/C2/C4/C6). Risk is
in the attention mask and ring bookkeeping; both have unit tests nearby (`attention_flash_tests.rs`).
