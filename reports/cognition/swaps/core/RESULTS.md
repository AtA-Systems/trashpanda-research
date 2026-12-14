# Experiment 3 — replacing the middle module

**Both comparison cores worked between the same independently trained outer
modules. They were not equally good on every input.** With E0 and D0 frozen,
C0 scored 99.211% and C1 scored 99.064%. The paired change was −0.146 percentage
points (95% case-bootstrap interval −0.301 to +0.008). C1 corrected 38 errors
and introduced 56 across 12,288 cases. No equivalence margin was specified.

| Fixed partners | C0 | C1 | C1 − C0 (pp) | Change by training seed (pp) |
|---|---:|---:|---:|---|
| E0, D0 (primary) | 99.211% | 99.064% | −0.146 | +0.415, +0.122, −0.977 |
| E0, D1 | 99.243% | 99.080% | −0.163 | +0.391, +0.122, −1.001 |
| E1, D0 | 99.552% | 99.715% | +0.163 | +0.098, +0.391, 0.000 |
| E1, D1 | 99.552% | 99.715% | +0.163 | +0.098, +0.391, 0.000 |

Seed 2 accounts for 55 of the 56 newly incorrect primary cases. With E1 the
average change went the other way. This argues for testing candidate replacements
against multiple partners and seeds, not ranking cores from a single assembly.

Both cores decoded clean pairs without observed error, whether read by D0 or
nearest answer anchor. D0 also read canonical answers without error. Breaking
either message boundary brought accuracy back to about one third. The three
stages use their messages; the task is still a finite comparison with a specified
three-answer vocabulary, not an open-ended reasoning test. The two cores share
an architecture, but have independent initialization and data.

## All pairings and controls

Deltas compare each row with `E0/C0/D0` on the same cases. Seed scores are accuracies (%) in order 0, 1, 2. A loss is a previously correct case now incorrect; a gain is the reverse. Counts pool the three replicates. Intervals are pointwise 95% paired bootstrap intervals in percentage points (pp) for the mean delta, conditional on these trained models. They do not measure variability across future training runs.

### All cases (12,288 evaluations per row)

| Pair / control | Accuracy | Seeds (%) | Δ pp | Interval (pp) | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|
| `E0/C0/D0` | 99.21% | 99.27, 99.80, 98.56 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `E0/C0/D1` | 99.24% | 99.27, 99.80, 98.66 | +0.03 | [-0.01, +0.08] | 2 | 6 |
| `E0/C0/shuffle_answer/D0` | 33.73% | 33.79, 33.62, 33.79 | -65.48 | [-66.29, -64.58] | 8086 | 40 |
| `E0/C1/D0` | 99.06% | 99.68, 99.93, 97.58 | -0.15 | [-0.30, +0.01] | 56 | 38 |
| `E0/C1/D1` | 99.08% | 99.66, 99.93, 97.66 | -0.13 | [-0.28, +0.02] | 53 | 37 |
| `E0/C1/shuffle_answer/D0` | 33.76% | 33.84, 33.67, 33.76 | -65.45 | [-66.30, -64.59] | 8083 | 40 |
| `E1/C0/D0` | 99.55% | 99.78, 99.10, 99.78 | +0.34 | [+0.18, +0.50] | 34 | 76 |
| `E1/C0/D1` | 99.55% | 99.78, 99.10, 99.78 | +0.34 | [+0.18, +0.50] | 34 | 76 |
| `E1/C1/D0` | 99.72% | 99.88, 99.49, 99.78 | +0.50 | [+0.34, +0.67] | 23 | 85 |
| `E1/C1/D1` | 99.72% | 99.88, 99.49, 99.78 | +0.50 | [+0.34, +0.67] | 23 | 85 |
| `oracle_answer/D0` | 100.00% | 100.00, 100.00, 100.00 | +0.79 | [+0.64, +0.94] | 0 | 97 |
| `oracle_pair/C0/D0` | 100.00% | 100.00, 100.00, 100.00 | +0.79 | [+0.64, +0.94] | 0 | 97 |
| `oracle_pair/C0/nearest` | 100.00% | 100.00, 100.00, 100.00 | +0.79 | [+0.64, +0.94] | 0 | 97 |
| `oracle_pair/C1/D0` | 100.00% | 100.00, 100.00, 100.00 | +0.79 | [+0.64, +0.94] | 0 | 97 |
| `oracle_pair/C1/nearest` | 100.00% | 100.00, 100.00, 100.00 | +0.79 | [+0.64, +0.94] | 0 | 97 |
| `shuffle_pair/C0/D0` | 33.73% | 33.79, 33.62, 33.79 | -65.48 | [-66.29, -64.58] | 8086 | 40 |
| `shuffle_pair/C1/D0` | 33.76% | 33.84, 33.67, 33.76 | -65.45 | [-66.30, -64.59] | 8083 | 40 |
| `zero_answer/D0` | 33.33% | 33.35, 33.33, 33.33 | -65.88 | [-66.72, -65.01] | 8125 | 30 |
| `zero_pair/C0/D0` | 33.33% | 33.33, 33.33, 33.33 | -65.89 | [-66.72, -65.03] | 8133 | 37 |
| `zero_pair/C1/D0` | 33.33% | 33.33, 33.33, 33.33 | -65.89 | [-66.72, -65.03] | 8133 | 37 |

## Evidence

[Protocol](../../../../docs/experiments/swaps-core.md) · [Execution and statistics](../../../../docs/experiments/swaps.md) · [Frozen plan](plan.json) · [Fresh-process CUDA pilot](pilot.json) · [Predictions, validation losses and selected weight hashes](results.json) · [Completion digest](complete.json) · [Per-seed statistics](summary.json)
