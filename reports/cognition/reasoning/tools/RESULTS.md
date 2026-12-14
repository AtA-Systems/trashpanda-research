# 10 — one core, four programs, two tools

**The same learned policy executed 24,576 calls across 12,288 two-step test cases.**
Every tool choice and required ordered argument matched the expert trace. All
final answers were correct. Each call was replayed independently against the
case's permutation or the modulo-10 calculator. The second call's first operand
matched the first live return in all 12,288 cases. No inference-time teacher
supplied the intermediate value.

| Program | Learned caller | Direct answer, no tools | Direct errors / 3,072 |
|---|---:|---:|---:|
| Add then look up | 100% | 9.99% | 2,765 |
| Look up then add | 100% | 9.21% | 2,789 |
| Look up twice | 100% | 12.99% | 2,673 |
| Add twice | 100% | 91.93% | 248 |

## One recorded example

Seed 0, test row 5 (zero-based) is the first lookup-then-add case. The encoder
mapped the four alias tokens `[11, 15, 2, 22]` to `[lookup_add, 1, 2, 8]`. The
first digit is a distractor. The private table was `[5, 8, 7, 9, 3, 6, 4, 0, 2, 1]`.

1. The policy requested `lookup(2)`. The tool returned **7**.
2. Given that return, the same policy requested `add_mod_10(7, 8)`. The tool
   returned **5**. The decoder saw only the final digit and predicted 5.

The table was available only to the tool, not either model. The raw artifact
includes both predicted calls and both returns for every case. Each action
stores `[tool, left, right]`; 0 means add and 1 means lookup (right ignored).
`diagnostic_call_*` rows are exact-call indicators encoded for scoring, not
answer predictions. To regenerate the private table use `tools.test_data(seed)`
from `scripts.reasoning` and select the same row.

## Interpretation

Returning zero instead of executing tools gave 10.16%. Adding one modulo ten
to just the first or just the second return made **every** answer incorrect.
Both second operations are bijective in the returned digit, so this is expected
when a correct policy relies on it. It does not measure error correction.

Lookup answers depend on hidden, per-case information that the direct model
cannot access. For computation alone the difference was smaller but still
observable: +8.07 percentage points on add/add. This is not a controlled estimate
of the value of tools alone: the caller received supervised traces, the direct
model learned from final answers, and the two have different parameter counts.
The program token specifies one of four familiar templates, the harness fixes two
steps, and the policy learns routing and argument construction. We did **not**
test deciding whether to call, dynamic stopping, failure handling, arbitrary APIs
or new programs. There is no persistent memory. See [tool definitions and
training](../../../../docs/experiments/reasoning-tools.md).

## Measurements

Mean exact accuracy (%) over three seeds. Each seed uses 4,096 distinct test worlds. Reference: `learned_tools`.

| Condition | Overall | add_lookup | lookup_add | lookup_lookup | add_add |
|---|---:|---:|---:|---:|---:|
| `learned_tools` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `corrupt_return_1` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `corrupt_return_2` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `diagnostic_call_1_exact` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `diagnostic_call_2_exact` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `direct_no_tools` | 31.03 | 9.99 | 9.21 | 12.99 | 91.93 |
| `disabled_tools` | 10.16 | 10.29 | 10.61 | 9.80 | 9.93 |
| `oracle_instruction` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `oracle_tools_instruction` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Paired differences

Seed accuracies (%) in order 0, 1, 2. Δ is condition minus reference in percentage points. The 95% paired intervals describe test-case variation conditional on these fits, not uncertainty across training runs. Counts are pooled across seeds.

| Condition | Seed scores | Δ pp | Interval (pp) | Errors |
|---|---:|---:|---:|---:|
| `learned_tools` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `corrupt_return_1` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `corrupt_return_2` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `diagnostic_call_1_exact` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `diagnostic_call_2_exact` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `direct_no_tools` | 31.76, 30.86, 30.47 | -68.97 | [-69.77, -68.17] | 8,475 |
| `disabled_tools` | 10.25, 9.74, 10.47 | -89.84 | [-90.38, -89.33] | 11,040 |
| `oracle_instruction` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `oracle_tools_instruction` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |

### Fit costs

Elapsed seconds per seed, including validation and selection but excluding data creation, checkpoint transfer and test scoring. These are single observations, not benchmarks.

| Fit | Parameters | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| `core` | 40,662 | 3.451 | 3.433 | 3.449 |
| `decoder` | 1,738 | 0.477 | 0.464 | 0.464 |
| `direct` | 36,490 | 3.072 | 2.994 | 2.800 |
| `encoder` | 4,430 | 0.732 | 0.450 | 0.445 |

[Protocol and reproduction](../../../../docs/experiments/reasoning.md) · [Plan](plan.json) · [CUDA recovery pilot](pilot.json) · [Raw predictions and fit metadata](results.json) · [Completion digest](complete.json) · [Per-group statistics](summary.json)
