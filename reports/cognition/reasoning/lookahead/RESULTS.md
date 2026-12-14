# 10D — Can predicted consequences prevent repeated actions?

**Two-step learned lookahead rescued 145 of the 154 failures observed in 10C
and introduced three new failures.** The original policies and test cases were
unchanged. Replacing the learned forecasts with exact tool outcomes eliminated
all clean failures under the same decision rule. Predicting consequences helped,
but an incorrect forecast can veto a move that would have worked.

## Clean results

Each policy ran on the same 12,288 examples (4,096 per seed). The totals below
count policy–case pairs, **not** 36,864 independent problems. The test cases
motivated the intervention, so this is a regression test, not fresh validation.

| Inference mode | Imitation failures | RL failures | Hybrid failures | Total | Rescued | New failures |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged 10C | 51 | 82 | 21 | 154 | — | — |
| Learned one-step | 42 | 77 | 10 | 129 | 38 | 13 |
| Learned two-step | 2 | 9 | 1 | 12 | 145 | 3 |
| Exact one-step | 34 | 74 | 8 | 116 | 38 | 0 |
| Exact two-step | 0 | 0 | 0 | 0 | 154 | 0 |
| Avoid retrying a previously attempted state/action | 5 | 21 | 2 | 28 | 126 | 0 |

| Policy | Reactive success | Learned two-step | Rescued / new | Two-step seeds 0, 1, 2 (%) | Δ pp [paired 95% interval] |
|---|---:|---:|---:|---|---:|
| Imitation | 99.585% | 99.984% | 51 / 2 | 99.976, 99.976, 100 | +0.399 [0.285, 0.521] |
| Reward only | 99.333% | 99.927% | 73 / 0 | 99.951, 99.951, 99.878 | +0.594 [0.464, 0.741] |
| Hybrid | 99.829% | 99.992% | 21 / 1 | 100, 99.976, 100 | +0.163 [0.090, 0.244] |

These intervals describe case sampling for these fixed fits, not new training
seeds. On the longer 5–8 call subset, learned two-step success was 99.983%,
99.844% and 99.983%, respectively. All clean failures were timeouts, not wrong
FINISH actions. The two-step filter changed 244 clean traces, not just the 154
original failures. It reduced total executed tool calls from 156,344 to 155,780,
but excess calls on successes rose from 92 to 205. This is not a compute saving:
two-step lookahead evaluates five additional hypothetical policy inputs per
decision. Neither cached forecasts nor these extra evaluations count as tool calls.

## What changed inside the loop

A separate 33,728-parameter network learned to predict both returned coordinates
from state and tool, without goals or policy labels. A supplied filter vetoed
moves predicted to leave the state unchanged. Two-step mode also simulated the
frozen policy's next choice and vetoed a predicted return to the starting state.
The policy chose among remaining tools; its FINISH decision was never overridden.
This is short-horizon cycle prevention, not a learned objective or a search tree.

Example: hybrid seed 0, row 44, start `(20,20)`, goal `(17,22)`.

```text
Reactive:  SWAP repeatedly at (20,20) → timeout
One step:  y+1 → (20,21) → alternate swaps with (21,20) → timeout
Two steps: y+1, y+1, x−1, x−1, x−1 → (17,22) → FINISH
```

One step can catch a no-op yet still miss a two-action cycle. The two-step route
here took the minimum five calls. The retry control reached this goal in eight.

## Where the predictor failed

Held-out next-state accuracy was 504/512, 498/512 and 502/512 by seed, or
**1,504/1,536 (97.92%)**. All three fit every training transition. The policy
benchmark mixes previously seen and unseen transitions. Each predictor selected
update 2,000 by validation loss. Fit times were 5.18, 5.00 and 4.53 seconds.

Post-hoc inspection of the 12 remaining clean failures found two patterns:

* Nine original RL failures remained. Each attempted a swap that the predictor
  modeled incorrectly. For example, seed 0 row 1364 predicted `(20,21)` from
  swapping `(21,19)` instead of the actual `(19,21)`. The reversal went undetected.
* Three previously successful cases now timed out: imitation seed 0 row 3496,
  imitation seed 1 row 2733 and hybrid seed 1 row 761. In each case the first
  changed decision vetoed a useful move because the forecast falsely implied a
  reversal. In row 3496, from `(25,25)` toward `(25,19)`, the predictor got the
  first decrement right but predicted the second would return to `(25,25)`
  rather than continue to `(25,23)`.

## Unexpected first returns

As in 10C, shift the actual first returned x by one unit, without warning. Even
the exact nominal forecast does not see this perturbation in advance.

| Inference mode | Imitation failures | RL failures | Hybrid failures | Rescued vs shocked reactive | New failures |
|---|---:|---:|---:|---:|---:|
| Reactive | 36 | 78 | 21 | — | — |
| Learned one-step | 35 | 76 | 13 | 27 | 16 |
| Learned two-step | 2 | 11 | 2 | 129 | 9 |
| Exact one-step | 28 | 73 | 11 | 27 | 4 |
| Exact two-step | 0 | 2 | 0 | 133 | 0 |
| Avoid retrying | 21 | 111 | 64 | 82 | 143 |

Retrying a move can be appropriate after a one-off disturbance. The simpler
retry rule worked well on clean cases but increased perturbed failures from 135
to 196. A useful follow-up is to test uncertainty-aware vetoes on fresh problems
and tools where revisiting a state is sometimes necessary.

## Audit

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0. Base revision
`e75be3e6e1f86c8e72a257c2ccb4d28dee912e46` plus the plan's frozen sources.
The nine parent weight hashes matched 10C. Seed 97 passed the fresh-process
recovery pilot. All three predictors were sealed before scoring. All 442,368
trajectories were replayed and checked against full-return digests, including
73,728 unmodified trajectories matched exactly against 10C. The T4 was released
after about 95 seconds of a one-hour ceiling. Zero assignments confirmed.
Observed balance 868.67 → 868.65 compute units, not a final invoice.

[Protocol and replay](../../../../docs/experiments/reasoning-lookahead.md) ·
[Parent study](../planning/RESULTS.md) · [Plan](plan.json) · [Pilot](pilot.json) ·
[Action logs and forecasts](results.json) · [Receipt](complete.json) · [Statistics](summary.json)
