# 7 — Is multi-step processing isolated in the core?

**The three-stage system followed all 12,288 routes correctly**, including all
4–6-hop routes after training and validation on 1–3 hops only. Graphs were new
in each test split. The token classifier could not see a complete edge, let alone
a chain. The answer decoder saw only the core's last ten-way vector.

The interventions show why the result needs a narrow interpretation:

- One read solved every one-hop case and none of the longer ones. Passing the
  start straight through never worked. Both results follow from the cycle design.
- Reordering complete facts preserved accuracy. Breaking the pairing between
  source and destination reduced accuracy to 6.89%. Removing the facts gave
  9.87%; shifting the core's answer to another case gave 9.55%.
- **A fixed equality matcher also scored 100%.** Repeated reads and the number
  of steps were supplied, not learned. The learned 10×10 key matcher worked in
  this structure, but learning it was not necessary for this problem.

This establishes a working boundary for computation and length extrapolation on
structured routes. It does not establish general reasoning, discovery of the
algorithm, or a learned decision about how many steps to take.

## Measurements

Mean exact accuracy (%) over three seeds. Each seed uses 4,096 distinct test worlds. Reference: `pipeline`.

| Condition | Overall | hop-1 | hop-2 | hop-3 | hop-4 | hop-5 | hop-6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pipeline` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `broken_bindings` | 6.88 | 0.00 | 10.05 | 8.39 | 8.35 | 8.11 | 6.40 |
| `fixed_equality` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `ideal_interface` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `no_core` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `one_read` | 16.67 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `query_only` | 9.87 | 9.47 | 8.64 | 10.59 | 9.13 | 11.53 | 9.87 |
| `reordered_facts` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `shuffled_answer` | 9.55 | 9.42 | 10.05 | 9.57 | 8.93 | 9.29 | 10.02 |
| `zero_answer` | 10.12 | 9.22 | 10.30 | 10.25 | 11.03 | 9.87 | 10.02 |

### Paired differences

Seed accuracies (%) in order 0, 1, 2. Δ is condition minus reference in percentage points. The 95% paired intervals describe test-case variation conditional on these fits, not uncertainty across training runs. Counts are pooled across seeds.

| Condition | Seed scores | Δ pp | Interval (pp) | Errors |
|---|---:|---:|---:|---:|
| `pipeline` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `broken_bindings` | 7.54, 6.79, 6.32 | -93.12 | [-93.54, -92.68] | 11,442 |
| `fixed_equality` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `ideal_interface` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `no_core` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `one_read` | 16.67, 16.67, 16.67 | -83.33 | [-83.98, -82.69] | 10,239 |
| `query_only` | 10.11, 9.62, 9.89 | -90.13 | [-90.66, -89.62] | 11,075 |
| `reordered_facts` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `shuffled_answer` | 9.59, 9.81, 9.23 | -90.45 | [-90.97, -89.94] | 11,115 |
| `zero_answer` | 9.91, 9.81, 10.62 | -89.88 | [-90.40, -89.35] | 11,045 |

### Fit costs

Elapsed seconds per seed, including validation and selection but excluding data creation, checkpoint transfer and test scoring. These are single observations, not benchmarks.

| Fit | Parameters | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| `in-symbol` | 2,762 | 0.871 | 0.850 | 0.797 |
| `out-symbol` | 1,354 | 0.791 | 0.805 | 0.974 |
| `reader` | 100 | 5.841 | 5.573 | 4.902 |

[Protocol and reproduction](../../../../docs/experiments/reasoning.md) · [Plan](plan.json) · [CUDA recovery pilot](pilot.json) · [Raw predictions and fit metadata](results.json) · [Completion digest](complete.json) · [Per-group statistics](summary.json)
