# Experiment 10B — learned termination and tool routing

**Primary contrast:** on new cases requiring 5–8 external calls, does a learned
controller beat the same weights forced to make two calls? Predict better exact
answer accuracy. This deliberately restrictive control isolates the effect of
the schedule, not superiority over all fixed-depth systems. Compare with an
independent direct predictor, a hand-coded oracle and a first-return intervention.
Report performance at every depth, including zero. Count a timeout as wrong.

## What the model gets

Each world has a starting digit and ten rows indexed by digit. Each row has
`a, b, operation, operand`. A separately trained encoder classifies one of two
aliases for each digit. A fixed dispatcher presents the shared core with only
`[current, a, b, operation, operand]` for the current row. No step count,
required length, future rows, trace, reward, target or private table enters it.
There is one temporary digit register, no cross-example memory. The expert rule:

* Equal signals `a == b`: FINISH with the current digit. Two rows match per
  world; the starting digit and dynamics determine which one is reached.
* Otherwise operation 0: ADD the current digit and operand modulo ten;
  1: LOOKUP the digit in a private random permutation; 2: THINK, replacing the
  digit internally by its nine's complement without an external call.

Only the oracle and data generator implement this rule explicitly. At inference
the core predicts action, left digit, right digit and internal digit. The learned
FINISH emits the left digit to a separately trained identity decoder. THINK
uses the predicted internal digit. ADD and LOOKUP feed the actual return into
the next decision. LOOKUP ignores the right slot. Each finished case leaves the
loop. After 12 decisions without FINISH the answer is −1. `trace` records
`[action, left, right or -100, next digit]` including FINISH. THINK also has a
supervised copy of the current digit in its left slot.

This is **supervised execution of a supplied local program**, not discovery of
plans, unrestricted internal thought or finding the cheapest solution to a goal.
The operation field suggests the next action but not whether to stop. The learned
stop rule can be reused with exactly the same inputs at any depth.

## Sampling and fitting

Generate 16,384 train, 2,048 validation and 4,096 test worlds per seed with
private permutations distinct within and across those splits. Construct a simple
path first and constrain the permutation and ADD operands accordingly. Thus
states never repeat on correct paths. Required external calls are balanced to
within one case per length: 0–4 for training/validation and 0–8 at test. Zero
means immediate FINISH. About half of paths with 1–7 calls contain one THINK.
Exclude three consecutive LOOKUPs (ignoring THINK) from training and validation;
require this pattern on about half of test cases of each depth ≥3. Compare it
with other patterns at depths 3–4 and separately at 5–8. This holds out a
composition, not the local operations or digit vocabulary.

Use independent two-hidden-layer ReLU MLPs trained on one-hot fields. Encoder
and decoder: 200 steps each, widths 48 and 32. Core and direct predictor: width
128, 2,000 steps each. The core learns from local expert decisions, summing head
cross-entropies per case, ignoring unused targets. The direct predictor gets the
whole encoded instruction but no private table or trace; it predicts only the
final answer. They differ in supervision and access to tools. The fixed-two
control suppresses FINISH until two external calls have been made, allows THINK,
then forces FINISH. Corruption adds one modulo ten to just the first tool return;
trajectories can reconverge. The oracle uses clean instructions and the trained
decoder. All learned evaluations run without teacher forcing.

Follow the [shared training and recovery procedure](reasoning.md) with a new
**single 3,600-second T4 limit**, including setup, restart check (97), training
(0–2), evaluation, retries and durable transfer. Freeze data/source hashes and
budgets before allocating. Score all seeds after sealing all fits. Report paired
answer accuracy with conditional case-bootstrap intervals, exact action traces,
FINISH timing against the expert decision number, tool arguments, calls beyond
required count, early/late stops and timeouts. Extra count is a lower bound on
wasted calls when the policy takes an incorrect path.

To reproduce use the commands in [the shared protocol](reasoning.md) with
`name=autonomy`, `scripts.reasoning.autonomy_run` instead of `scripts.reasoning.run`
and the one-hour deadline. Replace the summary command with:

```sh
python -m scripts.reasoning.autonomy_stats --raw "$out/results.json" --output "$out/summary.json"
```

[Results and recorded traces](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010B).
The summary also includes a post-hoc `posthoc` section comparing perturbed
predictions with an independent scalar replay of the perturbed expert rule.
