# Experiment 4 — composing familiar attributes into unfamiliar entities

**All four pairings generalized to withheld entities, with a measurable accuracy
loss.** Each example required both height and mass comparisons to be right. The
32 held-out height–mass combinations were excluded in both positions from all
training and validation data. Both entities in each unseen scene were held out.
Every individual rank was familiar. Counts below are for 6,144 evaluations per
stratum per assembly, including repeats of the same scenes with fresh noise.

| Encoder / decoder | Seen | Unseen | Unseen − seen (pp) | Errors seen → unseen |
|---|---:|---:|---:|---:|
| E0 / D0 | 99.919% | 97.591% | −2.327 | 5 → 148 |
| E0 / D1 | 99.821% | 98.210% | −1.611 | 11 → 110 |
| E1 / D0 | 99.919% | 98.405% | −1.514 | 5 → 98 |
| E1 / D1 | 99.951% | 98.910% | −1.042 | 3 → 67 |
| Clean anchors / D0 | 100% | 98.861% | −1.139 | 0 → 70 |
| Clean anchors / D1 | 100% | 99.219% | −0.781 | 0 → 48 |

The reference and E1/D0 looked identical in aggregate on familiar entities.
On unseen entities E1/D0 made 50 fewer errors. Changing only D0 to D1 also
improved unseen performance with either encoder. Width and initialization both
vary, so this does not isolate a width effect. Even without perceptual error,
neither reader achieved perfect held-out accuracy. The problem is not solely
how precisely the encoder writes the shared messages.

The nine classes are imbalanced but their frequencies match across strata.
A majority-class rule scores 19.92%. Shuffling messages within each stratum
scored 15.49–15.95%; a zero input produced a rare constant answer (3.125%).
These are not uniform nine-way chance baselines. Inputs have supplied slots
and the encoders process one familiar rank at a time. The new challenge is
recombination, not learning an unknown attribute, discovering slots or solving
unfamiliar tasks. Only one fixed partition of the 64 entities was tested.

## All pairings and controls

Deltas compare each row with `E0_D0` on the same cases. Seed scores are accuracies (%) in order 0, 1, 2. A loss is a previously correct case now incorrect; a gain is the reverse. Counts pool the three replicates. Intervals are pointwise 95% paired bootstrap intervals in percentage points (pp) for the mean delta, conditional on these trained models. They do not measure variability across future training runs.

### Seen cases (6,144 evaluations per row)

| Pair / control | Accuracy | Seeds (%) | Δ pp | Interval (pp) | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|
| `E0_D0` | 99.92% | 99.95, 100.00, 99.80 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `E0_D1` | 99.82% | 99.95, 99.95, 99.56 | -0.10 | [-0.23, +0.02] | 10 | 4 |
| `E1_D0` | 99.92% | 99.80, 99.95, 100.00 | +0.00 | [-0.10, +0.10] | 4 | 4 |
| `E1_D1` | 99.95% | 99.85, 100.00, 100.00 | +0.03 | [-0.05, +0.13] | 3 | 5 |
| `oracle_D0` | 100.00% | 100.00, 100.00, 100.00 | +0.08 | [+0.02, +0.16] | 0 | 5 |
| `oracle_D1` | 100.00% | 100.00, 100.00, 100.00 | +0.08 | [+0.02, +0.16] | 0 | 5 |
| `shuffled_E0_D0` | 15.49% | 15.87, 15.82, 14.79 | -84.42 | [-85.30, -83.51] | 5187 | 0 |
| `shuffled_E0_D1` | 15.51% | 15.87, 15.82, 14.84 | -84.41 | [-85.27, -83.54] | 5186 | 0 |
| `shuffled_E1_D0` | 15.49% | 15.82, 15.82, 14.84 | -84.42 | [-85.32, -83.53] | 5187 | 0 |
| `shuffled_E1_D1` | 15.51% | 15.87, 15.82, 14.84 | -84.41 | [-85.27, -83.54] | 5186 | 0 |
| `zero_D0` | 3.12% | 3.12, 3.12, 3.12 | -96.79 | [-97.23, -96.34] | 5947 | 0 |
| `zero_D1` | 3.12% | 3.12, 3.12, 3.12 | -96.79 | [-97.23, -96.34] | 5947 | 0 |

### Unseen cases (6,144 evaluations per row)

| Pair / control | Accuracy | Seeds (%) | Δ pp | Interval (pp) | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|
| `E0_D0` | 97.59% | 98.44, 97.46, 96.88 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `E0_D1` | 98.21% | 98.39, 98.29, 97.95 | +0.62 | [+0.16, +1.07] | 85 | 123 |
| `E1_D0` | 98.40% | 98.14, 98.39, 98.68 | +0.81 | [+0.44, +1.17] | 37 | 87 |
| `E1_D1` | 98.91% | 98.44, 99.07, 99.22 | +1.32 | [+0.88, +1.76] | 58 | 139 |
| `oracle_D0` | 98.86% | 99.02, 98.93, 98.63 | +1.27 | [+0.93, +1.60] | 16 | 94 |
| `oracle_D1` | 99.22% | 99.12, 99.32, 99.22 | +1.63 | [+1.19, +2.03] | 39 | 139 |
| `shuffled_E0_D0` | 15.76% | 15.92, 15.77, 15.58 | -81.84 | [-82.80, -80.83] | 5050 | 22 |
| `shuffled_E0_D1` | 15.84% | 15.62, 16.02, 15.87 | -81.75 | [-82.75, -80.76] | 5045 | 22 |
| `shuffled_E1_D0` | 15.95% | 15.82, 15.92, 16.11 | -81.64 | [-82.60, -80.68] | 5037 | 21 |
| `shuffled_E1_D1` | 15.82% | 15.38, 16.06, 16.02 | -81.77 | [-82.76, -80.78] | 5045 | 21 |
| `zero_D0` | 3.12% | 3.12, 3.12, 3.12 | -94.47 | [-95.02, -93.88] | 5804 | 0 |
| `zero_D1` | 3.12% | 3.12, 3.12, 3.12 | -94.47 | [-95.02, -93.88] | 5804 | 0 |

## Evidence

[Protocol](../../../../docs/experiments/swaps-composition.md) · [Execution and statistics](../../../../docs/experiments/swaps.md) · [Frozen plan](plan.json) · [Fresh-process CUDA pilot](pilot.json) · [Predictions, validation losses and selected weight hashes](results.json) · [Completion digest](complete.json) · [Per-seed statistics](summary.json)
