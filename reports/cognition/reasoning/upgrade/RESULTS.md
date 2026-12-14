# 9 — upgrading only the reasoning core

**Changing the core while holding both trained endpoints fixed increased accuracy
from 11.36% to 100%** (+88.64 percentage points, conditional 95% interval +88.09
to +89.20). The recurrent reader corrected 10,892 errors and introduced none on
12,288 new graphs. No encoder or decoder was retrained, adapted or recalibrated.

Both cores saw the same canonical inputs and targets, in the same batch order,
with 800 updates. The 31,498-parameter flat MLP concatenated all input slots and
had no built-in invariance to fact order. It scored 11.24% with perfect input
and direct argmax, so its failure cannot be attributed just to imperfect endpoints.
A random non-start choice would score about 11.11% in expectation. Every seed
selected the MLP's first validation checkpoint (step 100).

The recurrent model had only 100 trainable parameters, **plus a supplied algorithmic
structure**: masked repeated attention and the requested number of reads. Its
short-training version (1–3 hops) and long-training version (1–6 hops) both
scored 100% at every depth. Capping the former at three reads preserved all
1–3-hop answers and failed every 4–6-hop case, as expected on a ten-node cycle.

This demonstrates an upgrade through the same interface. It compares a poorly
suited baseline with a strongly task-specific architecture, not two similarly
capable reasoners or a parameter-matched scaling experiment. See also the
[fixed matching control](../isolation/RESULTS.md).

## Measurements

Mean exact accuracy (%) over three seeds. Each seed uses 4,096 distinct test worlds. Reference: `flat`.

| Condition | Overall | hop-1 | hop-2 | hop-3 | hop-4 | hop-5 | hop-6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat` | 11.36 | 10.64 | 11.81 | 12.15 | 11.71 | 10.26 | 11.58 |
| `capped_three` | 50.02 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 | 0.00 |
| `flat_clean` | 11.24 | 10.74 | 11.42 | 12.25 | 11.13 | 10.46 | 11.44 |
| `recurrent` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `recurrent_long` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Paired differences

Seed accuracies (%) in order 0, 1, 2. Δ is condition minus reference in percentage points. The 95% paired intervals describe test-case variation conditional on these fits, not uncertainty across training runs. Counts are pooled across seeds.

| Condition | Seed scores | Δ pp | Interval (pp) | Errors |
|---|---:|---:|---:|---:|
| `flat` | 11.08, 10.99, 12.01 | +0.00 | [+0.00, +0.00] | 10,892 |
| `capped_three` | 50.02, 50.02, 50.02 | +38.66 | [+37.59, +39.70] | 6,141 |
| `flat_clean` | 10.47, 10.94, 12.30 | -0.12 | [-0.45, +0.20] | 10,907 |
| `recurrent` | 100.00, 100.00, 100.00 | +88.64 | [+88.09, +89.20] | 0 |
| `recurrent_long` | 100.00, 100.00, 100.00 | +88.64 | [+88.09, +89.20] | 0 |

### Fit costs

Elapsed seconds per seed, including validation and selection but excluding data creation, checkpoint transfer and test scoring. These are single observations, not benchmarks.

| Fit | Parameters | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| `flat` | 31,498 | 2.010 | 1.828 | 1.860 |
| `in-symbol` | 2,762 | 0.940 | 1.004 | 0.806 |
| `long` | 100 | 5.308 | 4.929 | 5.653 |
| `out-symbol` | 1,354 | 0.810 | 0.766 | 0.818 |
| `reader` | 100 | 5.170 | 5.326 | 5.404 |

[Protocol and reproduction](../../../../docs/experiments/reasoning.md) · [Plan](plan.json) · [CUDA recovery pilot](pilot.json) · [Raw predictions and fit metadata](results.json) · [Completion digest](complete.json) · [Per-group statistics](summary.json)
