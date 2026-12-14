# Experiment 5 — learned dictionaries and explicit alignment

**The partners did not need hand-designed anchor vectors. They did need a shared
interpretation of the wire.** Each replicate trained two independent value
classifiers, A and B. Their normalized internal features for eight clean prototypes
became frozen dictionaries. The comparison-task encoders and decoders trained
separately; neither saw its learned partner's outputs during optimization.

| Encoder ↓ / decoder → | Fixed | A1 | A2 | B |
|---|---:|---:|---:|---:|
| Fixed | 98.49% | 52.61% | 53.29% | 59.94% |
| A1 | 57.49% | 99.76% | 99.85% | 46.72% |
| A2 | 56.97% | 99.86% | 99.87% | 47.14% |
| B | 53.31% | 50.90% | 49.72% | 99.37% |

A1 and A2 are different endpoint fits using the same A dictionary, **not** two
independently invented languages. Their four pairings averaged 99.76–99.87%.
B/B scored 99.37%. All five means exceeded the fixed reference (98.49%) in this
setup. This is not a general advantage for learned representations: the learned
conditions use additional classifier training and differ in geometry. A and B
also share the same supervised value identities, not just a training objective.

## Can a translation repair the mismatch?

| Forced crossing | No alignment | Linear map | Change (pp) |
|---|---:|---:|---:|
| A1 → B | 46.72% | 99.66% | +52.94 |
| B → A1 | 50.90% | 99.60% | +48.71 |

A minimum-norm map was fit without task-test labels or partner retraining. These
are large recoveries, but the map was given **all eight corresponding meanings**
in 16 dimensions. Eight linearly independent vectors can be mapped exactly to
arbitrary targets in this setting. The evidence is that the map also works on
noisy encoder outputs for those meanings. It does not test translation of an
unseen meaning, discovery of correspondences, or spontaneous alignment.

The clean A and B inputs yielded 100% observed accuracy. Shuffled and zero A
messages yielded 33.40% and 33.33%. Raw mismatches are not always at chance;
they may preserve some task information even when partner accuracy falls sharply.

## All pairings and controls

Deltas compare each row with `fixed/fixed` on the same cases. Seed scores are accuracies (%) in order 0, 1, 2. A loss is a previously correct case now incorrect; a gain is the reverse. Counts pool the three replicates. Intervals are pointwise 95% paired bootstrap intervals in percentage points (pp) for the mean delta, conditional on these trained models. They do not measure variability across future training runs.

### All cases (12,288 evaluations per row)

| Pair / control | Accuracy | Seeds (%) | Δ pp | Interval (pp) | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|
| `A1/A1` | 99.76% | 99.93, 99.68, 99.68 | +1.28 | [+1.07, +1.49] | 11 | 168 |
| `A1/A2` | 99.85% | 99.98, 99.66, 99.90 | +1.36 | [+1.15, +1.58] | 9 | 176 |
| `A1/B` | 46.72% | 43.60, 49.68, 46.88 | -51.77 | [-52.68, -50.81] | 6479 | 118 |
| `A1/fixed` | 57.49% | 64.18, 47.78, 60.50 | -41.00 | [-41.88, -40.10] | 5178 | 140 |
| `A2/A1` | 99.86% | 99.85, 99.93, 99.80 | +1.38 | [+1.16, +1.60] | 8 | 177 |
| `A2/A2` | 99.87% | 99.98, 99.66, 99.98 | +1.38 | [+1.18, +1.60] | 4 | 174 |
| `A2/B` | 47.14% | 44.87, 49.46, 47.07 | -51.35 | [-52.26, -50.41] | 6426 | 116 |
| `A2/fixed` | 56.97% | 63.67, 46.56, 60.69 | -41.51 | [-42.43, -40.58] | 5239 | 138 |
| `B/A1` | 50.90% | 38.26, 57.08, 57.35 | -47.59 | [-48.50, -46.68] | 5968 | 120 |
| `B/A2` | 49.72% | 38.50, 56.45, 54.22 | -48.76 | [-49.63, -47.89] | 6106 | 114 |
| `B/B` | 99.37% | 98.49, 100.00, 99.63 | +0.89 | [+0.66, +1.12] | 61 | 170 |
| `B/fixed` | 53.31% | 52.56, 58.35, 49.02 | -45.17 | [-46.06, -44.25] | 5656 | 105 |
| `aligned-A1/B` | 99.66% | 99.19, 100.00, 99.78 | +1.17 | [+0.94, +1.40] | 32 | 176 |
| `aligned-B/A1` | 99.60% | 99.93, 99.37, 99.51 | +1.11 | [+0.90, +1.33] | 27 | 164 |
| `fixed/A1` | 52.61% | 52.03, 39.99, 65.82 | -45.87 | [-46.79, -45.00] | 5747 | 110 |
| `fixed/A2` | 53.29% | 52.91, 42.16, 64.79 | -45.20 | [-46.13, -44.30] | 5667 | 113 |
| `fixed/B` | 59.94% | 57.45, 69.63, 52.73 | -38.55 | [-39.44, -37.66] | 4878 | 141 |
| `fixed/fixed` | 98.49% | 99.58, 97.66, 98.22 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `oracle-A` | 100.00% | 100.00, 100.00, 100.00 | +1.51 | [+1.30, +1.73] | 0 | 186 |
| `oracle-B` | 100.00% | 100.00, 100.00, 100.00 | +1.51 | [+1.30, +1.73] | 0 | 186 |
| `shuffled-A` | 33.40% | 34.11, 33.20, 32.89 | -65.09 | [-65.96, -64.22] | 8061 | 63 |
| `zero-A` | 33.33% | 33.33, 33.33, 33.33 | -65.16 | [-66.05, -64.27] | 8102 | 95 |

## Evidence

[Protocol](../../../../docs/experiments/swaps-learned.md) · [Execution and statistics](../../../../docs/experiments/swaps.md) · [Frozen plan](plan.json) · [Fresh-process CUDA pilot](pilot.json) · [Predictions, validation losses and selected weight hashes](results.json) · [Completion digest](complete.json) · [Per-seed statistics](summary.json)
