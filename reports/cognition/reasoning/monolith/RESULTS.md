# 11 — separate training versus end-to-end training

**Separate training and a continuous end-to-end model both solved every route.**
The end-to-end model with the exact same categorical interfaces as the modular
system did not: it scored 10.73%, including just 13.18% at one hop. Its best
validation losses (2.299, 2.303, 2.299) were close to uniform guessing (ln 10).
The failure was not confined to extrapolation beyond training lengths.

| Training recipe | Accuracy | Mean fit time per seed | Highest allocated MiB |
|---|---:|---:|---:|
| Separate stages | 100% | 6.98 s | 68.57 |
| Joint, identical graph | 10.73% | 19.02 s | 89.36 |
| Joint, continuous + residual query | 100% | 18.93 s | 89.36 |

All systems started from matching parameter tensors (4,216 parameters each)
and used 1,600 optimizer updates per seed. The first two used the same inference
graph. Separate training provided local token and output labels and canonical
core inputs. Joint training provided only final surface labels. The continuous
variant also changed two design choices: unit-length rather than categorical
vectors, and a residual query that favors matching identical representations.
This comparison does not isolate which change rescued end-to-end training.

The modular times sum three sequential fits; memory is their maximum, not sum.
These are process allocation peaks, not model sizes. Whole-graph updates cost
more than single-stage updates. Richer supervision and different compute per
step prevent a general efficiency claim. **The evidence supports a viable
modular design, not a universal accuracy advantage over end-to-end training.**

## Measurements

Mean exact accuracy (%) over three seeds. Each seed uses 4,096 distinct test worlds. Reference: `modular`.

| Condition | Overall | hop-1 | hop-2 | hop-3 | hop-4 | hop-5 | hop-6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `modular` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `continuous` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `joint` | 10.73 | 13.18 | 9.57 | 9.22 | 10.00 | 11.00 | 11.44 |

### Paired differences

Seed accuracies (%) in order 0, 1, 2. Δ is condition minus reference in percentage points. The 95% paired intervals describe test-case variation conditional on these fits, not uncertainty across training runs. Counts are pooled across seeds.

| Condition | Seed scores | Δ pp | Interval (pp) | Errors |
|---|---:|---:|---:|---:|
| `modular` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `continuous` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `joint` | 9.72, 10.47, 12.01 | -89.27 | [-89.81, -88.72] | 10,969 |

### Fit costs

Elapsed seconds per seed, including validation and selection but excluding data creation, checkpoint transfer and test scoring. These are single observations, not benchmarks.

| Fit | Parameters | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| `continuous` | 4,216 | 19.430 | 18.776 | 18.582 |
| `in-symbol` | 2,762 | 0.954 | 0.836 | 0.829 |
| `joint` | 4,216 | 20.129 | 18.538 | 18.394 |
| `out-symbol` | 1,354 | 1.016 | 0.825 | 0.816 |
| `reader` | 100 | 5.350 | 5.134 | 5.188 |

[Protocol and reproduction](../../../../docs/experiments/reasoning.md) · [Plan](plan.json) · [CUDA recovery pilot](pilot.json) · [Raw predictions and fit metadata](results.json) · [Completion digest](complete.json) · [Per-group statistics](summary.json)
