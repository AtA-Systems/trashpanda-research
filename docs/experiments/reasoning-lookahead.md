# 10D — Can predicted consequences prevent repeated actions?

The [10C policies](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010C) failed
by repeating a swap with period one or two. Freeze all nine trained policies.
**Primary comparison:** per training arm, count clean failures rescued and new
failures introduced by two-step learned forecasts versus unchanged reactive
inference. Expect one step to catch no-ops and two to catch reversals. Compare
optimality, total calls and shocks as secondary diagnostics. The evaluation
reuses the 10C cases that motivated this hypothesis: a paired regression study,
not a fresh independent estimate. Do not tune on these results.

## Independent predictor

For each seed enumerate 32 × 32 × 5 state/tool combinations, using only the
normal dispatcher to generate next-coordinate labels. Shuffle with Python RNG
930000 + seed. Split 4,096/512/512 train/validation/test, disjoint by state and
action together. No goal, policy or expert action enters this model. Use a
69→128→128→64 ReLU network, one-hot inputs and two 32-class output heads.
Minimize mean coordinate cross-entropy for 2,000 AdamW updates, LR .003, no
decay, norm clip 1, batch 128 with replacement; earliest minimum validation
loss every 100 steps. Report **both** coordinates correct on held-out transitions.
Cache the selected network's argmax predictions across the finite domain. No
true outcome replaces a prediction. The trajectory test mixes seen and unseen
transitions; the separate held-out metric tests the predictor itself.

## Decision rule and controls

For each original policy and paired case, retain its six logits and its own
FINISH choice. If it proposes a tool, pick the highest-scoring tool not vetoed;
if all are vetoed, fall back to the original choice. No tool-specific ban or
hand-coded goal-distance score. Use the actual returned state for each new
decision. The following modes have the same 12-decision limit:

| Mode | Veto rule |
|---|---|
| `reactive` | None. Must reproduce the 10C clean and perturbed traces exactly. |
| `one` | Candidate's predicted next state equals the current state. |
| `two` | Also veto if the unfiltered policy's next tool on the predicted state is predicted to return to the original state. Do not simulate beyond FINISH. |
| `exact1`, `exact2` | Same rules, substituting exact nominal transitions for the learned forecasts. |
| `retry` | No predictions. Veto actions previously attempted from this same state in this episode only. |

The two-step filter simulates one continuation per candidate, not a tree of all
possible plans. It evaluates five additional policy inputs per active decision.
The veto criterion is supplied; learning concerns dynamics, not whether a loop
is desirable. Retry uses temporary episode history only. No persistent memory.
Repeat each condition with 10C's unexpected first return (shift x by +1, or −1
at 31). Even exact forecasts do not anticipate that intervention.

## Run and verify

Freeze 10C plan, weight and trajectory identities before fitting. Three seeds
0–2, with pilot 97 for 4 versus 2/save/reload/2 updates. One 3,600-second T4
ceiling covering setup, all phases, retries and GPU verification. Seal the three
predictors before scoring. Report per-seed success, equal-seed mean and paired
case bootstrap differences (4,000 draws conditional on fitted models). Comparisons
share cases across policies and do not constitute independent replications.

Use the [10C reproduction procedure](reasoning-planning.md) to obtain the parent
checkpoints if needed. `PARENTS` is its durable directory containing `seed-0`
through `seed-2` or their restored payloads named `seed-0.pt` through `seed-2.pt`.
Only the 10D run is included in the new budget. Use the [shared procedure](reasoning.md)
with `name=lookahead`, module `scripts.reasoning.lookahead_run`, one-hour deadline
and `--parents "$PARENTS"` on each phase. For analysis without weights or GPU:

```sh
out=reports/cognition/reasoning/lookahead
python -m scripts.reasoning.lookahead_stats --raw "$out/results.json" \
  --parent reports/cognition/reasoning/planning/results.json --output /tmp/10d-check.json
cmp /tmp/10d-check.json "$out/summary.json"
```

`predictions` stores one action digit per decision. Replay reconstructs all
returned coordinates, checks the digest of each full 10C-format trace list and
compares reactive trajectories to 10C. `predictor.forecast` stores predicted
coordinate pairs ordered by x, y, then tool (fastest varying).

[Results and forecast tables](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010D)
