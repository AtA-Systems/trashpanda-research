# 10B — Can the core decide when to stop?

**Yes, on these local programs.** Without a requested length, the same learned
policy emitted FINISH at the expert decision on all 12,288 cases. Every answer
and full trace matched, including 5,460 cases requiring 5–8 external calls after
training on 0–4. Each seed scored 100%. This is evidence for learned termination
and repeated execution, **not** for inventing a plan from a goal.

## What actually looped

The 27,426-parameter core was applied once per decision. Each new digit selected
the next instruction row. The core saw that row and the current digit, not a
counter or future trace. Equal signals meant stop; otherwise the row indicated
an operation. The core learned that rule from expert decisions. THINK was a
learned nine's-complement operation, not unconstrained deliberation.

Seed 0, test row 2 (zero-based) used five calls and one internal transition:

```text
start 5 → THINK 4 → LOOKUP(4) = 7 → ADD(7,1) = 8
        → ADD(8,8) = 6 → ADD(6,6) = 2 → LOOKUP(2) = 3 → FINISH 3
```

Across the three seeds there were 21,471 additions, 27,669 lookups, 4,788 THINK
steps and 12,288 finishes. All 49,140 calls matched the required tools and ordered
arguments. Replay checked each external return. There were no extra or missing
calls, early or late stops, or adaptive timeouts. All 1,368 zero-call cases
finished immediately. All 4,095 cases containing three consecutive external
lookups (a pattern excluded from training and validation) were correct.

## Accuracy by required external calls

Percent correct; timeouts count as errors. Each depth has 1,365 cases except
zero (1,368). The clean oracle scored 100% throughout. The fixed control uses
the same trained components but forces FINISH after the second external call.

| Calls | Adaptive | Fixed two | Direct | First return +1 mod 10 |
|---:|---:|---:|---:|---:|
| 0 | 100 | 13.74 | 38.01 | 100 |
| 1 | 100 | 4.76 | 9.89 | 50.11 |
| 2 | 100 | 82.49 | 10.48 | 60.44 |
| 3 | 100 | 0 | 9.16 | 71.06 |
| 4 | 100 | 0 | 9.67 | 78.10 |
| 5 | 100 | 0 | 11.43 | 81.76 |
| 6 | 100 | 0 | 10.48 | 88.13 |
| 7 | 100 | 0 | 10.70 | 87.55 |
| 8 | 100 | 0 | 10.33 | 90.55 |
| **5–8** | **100** | **0** | **10.73** | **87.00** |
| **All** | **100** | **11.22** | **13.35** | **78.64** |

The primary difference on 5–8 calls was +100 percentage points (case-bootstrap
95% interval +100 to +100, conditional on these fits). This is structurally easy:
correct paths never repeat a digit, so stopping at two cannot reach a later
terminal digit on the same path. Even at depth two an internal THINK can follow
the second call. Fixed-two timed out on 492 cases. The direct MLP had neither
the private table nor intermediate supervision. Neither control rules out other
capable approaches. Zero observed errors do not guarantee new-seed performance.

## Why corrupting the first return often preserved the answer

The intervention lowered accuracy to 75.96% on the 10,920 cases with calls,
including 756 timeouts. **This is not evidence of learned error correction.**
A post-hoc scalar replay of the expert rule under the same corruption reached
the original answer in 8,165 cases: the wrong path can lead back to the same
stop. The perturbed expert instead reached a different terminal in 1,832 cases
and timed out in 923. The learned prediction disagreed with this perturbed
expert on 167 cases. All 167 involved a perturbed expert path reaching ADD with
operand zero, a self-loop never required on the simple training paths. We did
not record corrupted traces, so the precise divergence step is unknown. This
analysis used the saved predictions only; it did not change training or selection.

## Run record

One Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0. Base revision
`e75be3e6e1f86c8e72a257c2ccb4d28dee912e46` plus the frozen source hashes in
the plan. Seed 97 passed fresh-process checkpoint recovery. Seeds 0–2 were
sealed before scoring. All four components selected by validation loss only.
About three minutes elapsed from allocation request to release, under the
one-hour ceiling. The pre-stop session query stalled after verified download;
the recorded endpoint was stopped directly. Zero active assignments confirmed.
Observed balance 868.88 → 868.82 compute units, not a final invoice.

[Protocol](../../../../docs/experiments/reasoning-autonomy.md) · [Plan](plan.json) ·
[Recovery pilot](pilot.json) · [Predictions and traces](results.json) ·
[Receipt](complete.json) · [Statistics and seed scores](summary.json)
