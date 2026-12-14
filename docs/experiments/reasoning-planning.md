# 10C — Goal-directed tool selection without operation hints

**Primary question.** Can a reward-only policy or a hybrid match imitation on
new start/goal pairs whose shortest routes require 5–8 calls, after training
from pairs requiring 0–4? Measure FINISH at the exact goal, not just visiting it.
Expect imitation to be a strong reference, and reward-only learning to be more
vulnerable to premature stopping. Compare final checkpoints, not best-of-test.

## Task

An episode starts at an integer pair `(x,y)` in a 32×32 grid. The target is
`(gx,gy)`. At every decision a shared core chooses one action: `0: x+1`,
`1: x−1`, `2: y+1`, `3: y−1`, `4: swap x,y` or `5: FINISH`. Moves clamp at the
edges. Only the dispatcher updates the live state. No operation instruction,
required length, remaining steps, reward or expert action enters the test policy.
The environment allows 12 decisions including FINISH; 12 calls without FINISH
is a timeout. FINISH cannot write the desired answer into the state.

This isolates the core: interfaces are fixed, not new learned codecs. The input
encoder supplies the four coordinates scaled by 1/32, the four signed differences
between each target and each current coordinate scaled by 1/8, and their signs.
These engineered comparisons help routing, including swaps. The action decoder
uses argmax at test. There is no hidden history, persistent memory or internal
search tree; this measures closed-loop control, not explicit lookahead. Different
sequences can be equally good.

The oracle chooses the shorter of direct Manhattan distance and one swap followed
by Manhattan moves. Swaps commute past moves by exchanging axes, and two swaps
cancel. This proves the minimum; separate tests check it by breadth-first search.
The direct-only greedy control never swaps. Both controls decide again on the
actual state. The first-return intervention changes the actual returned x by +1
(or −1 at 31), without telling the policy. It is not an observation-only error.

## Frozen design

* Three paired seeds 0–2, pilot 97 only. Within each seed draw disjoint ordered
  starting pairs from depth buckets. Train/validation/test sizes are 16,384 / 2,048 /
  4,096 including 512 / 128 / 256 already solved. Balance remaining examples
  equally over positive depths. Intermediate states can recur and exploratory RL
  can visit longer distances. This is a holdout of **starting pairs**, not a claim
  that every state or subproblem is new. No training shock.
* Equal initialization, batch order, 3,000 updates per arm, two width-96 ReLU
  layers, six action logits and a scalar value output. AdamW, .001 learning rate,
  no decay, norm clip 1, batch 128 with replacement. Compare fixed final weights.
  Validation every 100 steps reports fraction failed + .03 × mean calls. It does
  not select weights. Equal steps do not imply equal environment calls or FLOPs.
* **Imitation:** cross-entropy on one canonical optimal next action per training
  pair (swap if strictly better, then resolve x before y). **RL:** on-policy
  sampled episodes, no demonstrations. Reward +1 on success, −.4 on wrong finish
  or timeout, −.03 per call. Undiscounted Monte Carlo policy gradient with a
  learned value baseline, half squared value loss and entropy bonus .025 per
  active decision. Gumbel sampling uses seed and update, including after restart.
  **Hybrid:** first 1,000 imitation updates then 2,000 RL updates, retaining
  weights and optimizer. Every arm sees the same starting cases at each update.
* One T4, one absolute 3,600-second ceiling including setup, checkpoint transfer,
  retries and GPU evaluation. Reuse the [recovery procedure](reasoning.md):
  compare four uninterrupted updates against two/save/fresh process/two for
  every arm, including reward sampling in RL. Hybrid's restart pilot covers its
  initial imitation phase only. Seal all three replicates before test scoring.

## Scoring and replay

Report equal-seed success, pooled optimal successes and counts, excess calls on
successes, wrong stops and timeouts. Under perturbation optimality on positive
starts is conditional on the actual first move (1 + best remaining distance).
Recovery is conditional on clean success, positive depth and a delivered shock;
also compare unconditional shocked performance because denominators can differ.
Paired differences are against imitation in the same condition, with 4,000
within-seed bootstrap draws, conditional on fitted models, not future training.

`predictions` stores each trajectory as a string, three base-32 characters per
event: action, returned x, returned y, alphabet `0123456789abcdefghijklmnopqrstuv`.
The statistics command regenerates starting states and rejects invalid returns,
missing events or steps after FINISH. To reproduce, follow the [shared protocol](reasoning.md)
with `name=planning`, `scripts.reasoning.planning_run` and the one-hour deadline.
Replace the analysis command with:

```sh
python -m scripts.reasoning.planning_stats --raw "$out/results.json" --output "$out/summary.json"
```

[Results and recorded trajectories](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010C)
