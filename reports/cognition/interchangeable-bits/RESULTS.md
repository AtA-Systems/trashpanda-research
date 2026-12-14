# Interchangeable bits: replacing one component at a time

**The reference encoder and decoder (E0/D0) correctly compared 3,999 of 4,096
noisy input pairs: 97.63% accuracy** (95% Wilson interval 97.12–98.05%). Neither
component had trained with its partner. All 25 combinations that used the same
semantic anchors worked without retraining or calibration. Accuracy ranged from
95.21% to 99.98%. Compatibility did not guarantee unchanged accuracy.

## Primary comparisons

Only the named component changes relative to E0/D0. Harm and gain count examples
that changed from correct to incorrect or vice versa. The paired 95% intervals
are in percentage points (pp), using 1,000 whole-example bootstrap samples, seed 0.

| Pair | Accuracy | Δ pp | 95% interval (pp) | Harm | Gain | Parameters | µs/batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0/D0 | 97.632% | +0.000 | [+0.000, +0.000] | 0 | 0 | 12,755 | 351.2 |
| E1/D0 | 96.045% | -1.587 | [-2.051, -1.123] | 77 | 12 | 8,595 | 326.3 |
| E2/D0 | 95.850% | -1.782 | [-2.271, -1.270] | 89 | 16 | 10,419 | 347.2 |
| E3/D0 | 98.853% | +1.221 | [+0.830, +1.636] | 9 | 59 | 15,603 | 326.1 |
| E4/D0 | 99.854% | +2.222 | [+1.709, +2.710] | 4 | 95 | 18,963 | 393.4 |
| E0/D1 | 97.754% | +0.122 | [-0.171, +0.415] | 16 | 21 | 8,499 | 362.7 |
| E0/D2 | 97.900% | +0.269 | [+0.000, +0.562] | 14 | 25 | 10,371 | 336.3 |
| E0/D3 | 98.584% | +0.952 | [+0.610, +1.318] | 8 | 47 | 15,651 | 331.7 |
| E0/D4 | 98.755% | +1.123 | [+0.781, +1.489] | 5 | 51 | 19,059 | 352.9 |

Replacing E0 with E4 while keeping D0 fixed corrected 95 mistakes and introduced
4 new ones. It also raised parameter count by 49%. E2 instead introduced 89 errors
and corrected 16. The first two decoder swaps had small positive observed deltas,
but their intervals include zero. Model width and seed vary together; these are
comparisons of particular trained components, not causal estimates of width effects.

## All shared-contract pairings

Cells show accuracy and error count on the same 4,096 examples. Rows are encoders,
columns are decoders. Pairings changing both components are secondary comparisons.

| | D0 | D1 | D2 | D3 | D4 |
|---|---:|---:|---:|---:|---:|
| E0 | 97.632% (97) | 97.754% (92) | 97.900% (86) | 98.584% (58) | 98.755% (51) |
| E1 | 96.045% (162) | 95.630% (179) | 96.533% (142) | 97.510% (102) | 97.534% (101) |
| E2 | 95.850% (170) | 95.215% (196) | 96.069% (161) | 96.826% (130) | 97.388% (107) |
| E3 | 98.853% (47) | 98.633% (56) | 99.194% (33) | 99.414% (24) | 99.707% (12) |
| E4 | 99.854% (6) | 99.805% (8) | 99.951% (2) | 99.976% (1) | 99.976% (1) |

## Does the meaning of the interface matter?

The private-basis pair scored **97.41%** with its own anchors. The contract check
rejected both same-shape mismatches. Forcing them solely as diagnostics gave
50.85% for Eprivate/D0 and 42.68% for E0/Dprivate. Shuffled messages scored
33.62% and zero messages 33.33%. Reloading E0 reproduced its outputs exactly.
The evidence supports replacement under this engineered semantic contract, not
interoperability based on tensor shape alone.

The test covers fresh noise on familiar values, not new concepts or language.
Pairings reuse components. Intervals describe test-example uncertainty, not
variation across future models, and are not simultaneous intervals. All pairings
use 128 bytes per example. Latency is the median of seven same-device forward
passes at batch 128 after two warmups, not transfer time or a throughput guarantee.

## Execution and evidence

- [Protocol](../../../docs/experiments/interchangeable-bits.md) and [v2 plan](plan-v2.json).
  The unexecuted [original](plan.json) is preserved. Only the source manifest,
  plan version and runtime ceiling changed. No outcomes informed selection.
- Tesla T4 (15,637,086,208 bytes), CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13.18,
  strict deterministic algorithms. [Pilot](pilot.json): both roles resumed in
  a fresh process from Drive via the controller and matched uninterrupted training
  at rtol 1e-5, atol 1e-6, including optimizer state and selected weights.
- Six encoders × 800 and six decoders × 1,200 updates. All 120 boundaries were
  acknowledged after durable verification. Selection used validation loss only.
  Each component retained one recovery bundle including its best weights.
- [Raw predictions and timings](results.json), [completion digest](complete.json)
  and [paired summary](summary.json), including every pair's resource deltas.
  To regenerate the summary from the repository root, run:

```sh
python -m scripts.interchangeable_bits_summary \
  --raw reports/cognition/interchangeable-bits/results.json --output runs/bits-summary.json
```
