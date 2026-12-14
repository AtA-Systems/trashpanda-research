# Experiment 6 — translating meanings never paired during alignment

**The map generalized, but it needed enough examples of how the two attributes
combine.** With 16 correct correspondences out of 64, a regularized linear map
recovered the exact held-out meaning 51.25% of the time, compared with 1.01% for
no map. That is **+50.24 percentage points** (paired meaning-bootstrap 95%
interval +43.95 to +56.45). With 32 pairs accuracy reached **92.44%**.

Both networks learned all 64 meanings individually from separate noisy views.
Only the translation between their hidden states was new. We required both
attributes to be correct and allowed all 64 outputs. A uniform guess would
score 1.56%. The two networks shared factor labels and architecture but not
sensory codes, hidden-state targets, weights or training instances.

## Held-out accuracy

All partial maps were scored on the same 32 unpaired IDs within each training
seed. The full map intentionally includes those IDs and is a calibration
benchmark, not a held-out alignment result. Native uses the source model's own
head. The other conditions use the target model's head without further training.

| Condition | A → B | B → A | Mean | Seed means 0 / 1 / 2 (%) | Δ vs raw (pp), 95% interval |
|---|---:|---:|---:|---|---:|
| Native | 100.00% | 100.00% | 100.00% | 100.00 / 100.00 / 100.00 | +98.99 [+97.78, +99.83] |
| No map | 1.51% | 0.51% | 1.01% | 1.15 / 1.77 / 0.11 | +0.00 [+0.00, +0.00] |
| 16 incorrect pairs | 0.07% | 1.73% | 0.90% | 0.00 / 1.15 / 1.55 | -0.11 [-1.71, +1.52] |
| 8 pairs | 10.45% | 14.81% | 12.63% | 15.14 / 18.01 / 4.75 | +11.62 [+7.14, +16.32] |
| 16 pairs (primary) | 52.63% | 49.88% | 51.25% | 67.81 / 50.74 / 35.21 | +50.24 [+43.95, +56.45] |
| 24 pairs | 82.68% | 74.61% | 78.65% | 91.33 / 81.32 / 63.28 | +77.64 [+72.87, +82.18] |
| 32 pairs | 90.67% | 94.21% | 92.44% | 97.36 / 87.23 / 92.72 | +91.43 [+87.85, +94.55] |
| All 64 (calibration) | 99.85% | 99.98% | 99.91% | 99.96 / 100.00 / 99.78 | +98.91 [+97.67, +99.75] |
| 16 pairs, no regularization | 9.08% | 11.02% | 10.05% | 18.49 / 4.76 / 6.90 | +9.04 [+5.46, +12.74] |

## What changed as the vocabulary grew?

- **Coverage alone was insufficient.** The eight-pair set contains every individual
  attribute value, but each value occurs with exactly one partner. This leaves
  the contribution of each attribute ambiguous. At 16 pairs each value appears
  twice, at 24 three times, and at 32 four times. Mean accuracy improved at every
  step in each replicate, though not for every individual direction.
- **Correct correspondences mattered.** Deranging all 16 targets produced 0.90%.
  Fitting the correct pairs with the unregularized pseudoinverse used in
  experiment 5 produced 10.05%. With the same pairs, the prespecified ridge
  penalty gave 51.25%. Regularization helped here; no search over penalties was run.
- **Averages conceal uneven transfer.** At 16 pairs the seed means ranged from
  35.21% to 67.81%. After averaging directions, 22, 16 and 9 of the 32 held-out
  meanings respectively were correct on more than half their views. At 32 pairs
  those counts rose to 32, 30 and 30. These are counts per partition, not 96
  distinct concepts. Native performance was perfect on the tested views, so
  endpoint recognition alone does not explain the remaining transfer gap.

## Scope and evidence

The data support a **partly learnable translation between supervised, structured
representations**. They do not show that two arbitrary models share a language,
that the translator can discover correspondences, or that a new concept can be
learned without examples. Each replicate varies both model training and the
partition. Three replicates cannot disentangle those sources of variation.

We evaluated 128 noisy views × 32 meanings × 3 seeds × 2 directions = 24,576
predictions per condition. The intervals resample whole meanings within each
fixed seed, pairing directions and preserving all noise replicates (4,000 draws,
RNG seed 0). They describe case variation conditional on these fits, not
uncertainty for new networks or tasks. No condition was selected after testing.

The T4 run trained six classifiers for 7,200 updates in total, excluding the
fresh-process recovery pilot. All three seed bundles were committed before scoring.
Earlier experiments were not rerun. Experiment 5 evaluated a different output task,
so its percentages are not a matched baseline.

[Protocol and reproduction](../../../../docs/experiments/swaps-transfer.md) ·
[Frozen plan and partitions](plan.json) · [Pilot](pilot.json) ·
[Predictions and selected weight hashes](results.json) · [Completion digest](complete.json) ·
[Directional, per-seed and per-meaning scores](summary.json)
