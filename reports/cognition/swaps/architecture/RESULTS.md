# Experiment 2 — swapping architectures

**The shared interface worked across all three model families, but the effect of
a swap depended on its partner.** On this eight-value comparison task, none of
the six mixed-family pairs required calibration or joint training. Each number is
mean accuracy over three separately trained replicates and 4,096 examples per replicate.

| Encoder ↓ / decoder → | MLP | Residual MLP | Transformer |
|---|---:|---:|---:|
| MLP | 98.779% | 98.682% | 99.984% |
| Residual MLP | 96.313% | 96.167% | 99.976% |
| Transformer | 100.000% | 100.000% | 100.000% |

Keeping the MLP decoder and replacing the MLP encoder with the residual version
increased errors from 150 to 453 out of 12,288. With the transformer decoder,
that same encoder substitution changed the count from two to three. There is
no consistent advantage to matching the two architecture families. The transformer
encoder gave zero observed errors for each decoder, not proof of zero future risk.

All decoders classified every clean canonical message correctly. Shuffling whole
messages gave 32.60–32.72%, and the zero wire gave 33.33%. The reload control
was exact. This points to differences in producing and reading approximate wires,
not difficulty decoding ideal anchors. The transformer can mix both inputs, unlike
the slotwise MLP encoders. Parameters per component were close (6,111–6,467), not
identical; compute was not matched. Noise could not flip the sign of any input
coordinate, so this is an easy, finite-vocabulary test, not a transformer benchmark.

## All pairings and controls

Deltas compare each row with `mlp/mlp` on the same cases. Seed scores are accuracies (%) in order 0, 1, 2. A loss is a previously correct case now incorrect; a gain is the reverse. Counts pool the three replicates. Intervals are pointwise 95% paired bootstrap intervals in percentage points (pp) for the mean delta, conditional on these trained models. They do not measure variability across future training runs.

### All cases (12,288 evaluations per row)

| Pair / control | Accuracy | Seeds (%) | Δ pp | Interval (pp) | Losses | Gains |
|---|---:|---:|---:|---:|---:|---:|
| `canonical/mlp` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `canonical/residual` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `canonical/transformer` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `mlp/mlp` | 98.78% | 97.71, 99.27, 99.37 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `mlp/residual` | 98.68% | 97.49, 99.27, 99.29 | -0.10 | [-0.20, -0.01] | 23 | 11 |
| `mlp/transformer` | 99.98% | 99.95, 100.00, 100.00 | +1.20 | [+1.02, +1.40] | 0 | 148 |
| `residual/mlp` | 96.31% | 95.85, 95.83, 97.27 | -2.47 | [-2.76, -2.17] | 320 | 17 |
| `residual/residual` | 96.17% | 95.85, 95.97, 96.68 | -2.61 | [-2.91, -2.32] | 336 | 15 |
| `residual/transformer` | 99.98% | 99.98, 100.00, 99.95 | +1.20 | [+1.01, +1.39] | 0 | 147 |
| `sham` | 98.78% | 97.71, 99.27, 99.37 | +0.00 | [+0.00, +0.00] | 0 | 0 |
| `shuffled/mlp` | 32.71% | 32.67, 32.45, 33.01 | -66.07 | [-66.93, -65.21] | 8169 | 50 |
| `shuffled/residual` | 32.72% | 32.69, 32.52, 32.96 | -66.06 | [-66.92, -65.19] | 8167 | 50 |
| `shuffled/transformer` | 32.60% | 32.69, 32.23, 32.89 | -66.18 | [-67.03, -65.31] | 8185 | 53 |
| `transformer/mlp` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `transformer/residual` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `transformer/transformer` | 100.00% | 100.00, 100.00, 100.00 | +1.22 | [+1.03, +1.42] | 0 | 150 |
| `zero/mlp` | 33.33% | 33.33, 33.33, 33.33 | -65.45 | [-66.29, -64.57] | 8128 | 85 |
| `zero/residual` | 33.33% | 33.33, 33.33, 33.33 | -65.45 | [-66.29, -64.57] | 8128 | 85 |
| `zero/transformer` | 33.33% | 33.33, 33.33, 33.33 | -65.45 | [-66.32, -64.61] | 8120 | 77 |

## Evidence

[Protocol](../../../../docs/experiments/swaps-architecture.md) · [Execution and statistics](../../../../docs/experiments/swaps.md) · [Frozen plan](plan.json) · [Fresh-process CUDA pilot](pilot.json) · [Predictions, validation losses and selected weight hashes](results.json) · [Completion digest](complete.json) · [Per-seed statistics](summary.json)
