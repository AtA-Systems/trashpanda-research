# 10C — Goal-directed tool selection

**Reward-only training reached the goal and stopped on 5,678 of 5,760 longer
problems (98.58%) without ever receiving expert actions.** The hybrid had the
highest three-seed mean (99.70%), followed by imitation (99.17%). All three used
the same fixed coordinate encoder, 11,239-parameter core and action decoder.
No instruction specified which tool to call, how many calls to make or when to
stop. The task still supplies signed comparisons between current and target
coordinates. It tests a reactive strategy, not whether the core searches ahead.

## Main comparison

Success means FINISH at the exact target within 12 decisions. Training started
at optimal distances 0–4. Exploration could visit more distant intermediate
states. Depth 5–8 is a holdout of **starting problems**, not all states.

| Policy | All 12,288 | 0–4 calls | 5–8 calls | Long seeds 0 / 1 / 2 (%) | Long Δ vs imitation, pp (95% interval) |
|---|---:|---:|---:|---|---|
| Imitation | 99.58% | 99.95% | 99.17% | 99.48 / 99.27 / 98.75 | reference |
| Reward only | 99.33% | 100% | 98.58% | 98.65 / 98.54 / 98.54 | −0.59 [−0.95, −0.26] |
| Imitation → reward | 99.83% | 99.94% | 99.70% | 99.43 / 99.74 / 99.95 | +0.54 [+0.31, +0.78] |
| Greedy without swap | 72.18% | 79.14% | 64.29% | 63.96 / 64.43 / 64.48 | −34.88 [−36.13, −33.58] |
| Shortest-path oracle | 100% | 100% | 100% | 100 / 100 / 100 | +0.83 [+0.61, +1.08] |

The hybrid advantage was small and did not hold on seed 0. The paired intervals
measure case variation conditional on these fits, not new training seeds. The
hybrid solved 31 more long cases than imitation; reward-only solved 34 fewer.
On the hardest depth (eight), success was 99.44% hybrid, 98.82% imitation and
95.90% reward only. All immediately stopped on all 768 already-solved cases.

## Call efficiency and the shared failure mode

| Policy | Successes | Shortest successes | Extra calls on successes | Mean calls, all | Timeouts | Mean fit per seed |
|---|---:|---:|---:|---:|---:|---:|
| Imitation | 12,237 | 12,187 | 54 | 4.244 | 51 | 9.75 s |
| Reward only | 12,206 | 12,195 | 11 | 4.249 | 82 | 109.45 s |
| Hybrid | 12,267 | 12,250 | 27 | 4.230 | 21 | 76.29 s |
| Greedy | 8,869 | 7,936 | 3,425 | 6.431 | 3,419 | — |
| Oracle | 12,288 | 12,288 | 0 | 4.219 | 0 | — |

There were **no wrong FINISH actions** on clean cases. A post-hoc inspection
of the first repeated state on each failed learned trajectory found only swaps:

| Policy | Swap equal coordinates (no change) | Swap back and forth |
|---|---:|---:|
| Imitation | 19 | 32 |
| Reward only | 18 | 64 |
| Hybrid | 16 | 5 |

For example, hybrid seed 0, row 44, repeatedly swapped `(20,20)` while trying
to reach `(17,22)`. Imitation seed 0, row 615 alternated `(7,0)` and `(0,7)`
while aiming for `(1,1)`. These policies are deterministic and see no history:
returning to the same state with the same goal forces the same action again.
Increasing the cap alone would not help. A useful next test is whether a learned
prediction of action outcomes can prevent cycles without banning swaps by hand.

## Unexpected tool returns

After the first call, perturb the returned x by one unit. The new value becomes
the actual state. This can make a route shorter or longer. Conditional recovery
counts only clean successes that required calls and actually received a shock.

| Policy | All shocked success | Recovered / eligible | Recovery |
|---|---:|---:|---:|
| Imitation | 99.71% | 11,448 / 11,469 | 99.82% |
| Reward only | 99.37% | 11,403 / 11,438 | 99.69% |
| Hybrid | 99.83% | 11,483 / 11,499 | 99.86% |
| Greedy | 72.05% | 8,015 / 8,101 | 98.94% |
| Oracle | 100% | 11,520 / 11,520 | 100% |

One recorded reward-only example (seed 0, row 57, zero-based):

```text
Start (9,25), target (26,14)
Clean:   SWAP → (25,9) → x+1 → (26,9) → five y+1 calls → FINISH
Shocked: SWAP → (26,9)                → five y+1 calls → FINISH
```

The policy used the changed state and skipped an unnecessary move. This does
not demonstrate explicit fault detection or general recovery from broken APIs.

## Audit and artifacts

The plan was frozen before GPU allocation. Base revision
`e75be3e6e1f86c8e72a257c2ccb4d28dee912e46` plus the plan's source hashes.
One T4, PyTorch 2.14.1+cu130, CUDA 13.0. The seed-97 fresh-process pilot passed.
Three paired seeds × three training arms × 3,000 updates, selecting final weights
only. Equal update counts do not match compute: reward learning samples whole
trajectories. The three checkpoints were sealed before test evaluation. All
122,880 clean and perturbed trajectories (including controls) were independently
replayed against regenerated starts and goals. The controller verified durable
transfer and released the T4 after about 11 minutes 10 seconds of the shared
hour. Zero active assignments confirmed. Observed balance 868.82 → 868.67
compute units; not a final invoice.

[Protocol and reproduction](../../../../docs/experiments/reasoning-planning.md) ·
[Plan](plan.json) · [Pilot](pilot.json) · [Raw traces](results.json) ·
[Completion digest](complete.json) · [All strata and seed scores](summary.json)
