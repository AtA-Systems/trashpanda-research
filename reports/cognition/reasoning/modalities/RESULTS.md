# 8 — can one frozen core serve different inputs and outputs?

**All nine combinations produced the correct destination on every test case.**
Each seed used exactly one frozen reader for all pairs, with three separately
trained input encoders and three separately trained output decoders. Neither the
reader nor the interfaces were fine-tuned for a particular partner.

| Input ↓ / output → | Symbol | Four-letter name | Digit stencil |
|---|---:|---:|---:|
| Symbol | 100% | 100% | 100% |
| Four-letter name | 100% | 100% | 100% |
| Digit stencil | 100% | 100% | 100% |

These are nine views of the **same** 12,288 test worlds, not nine independent
replications. Rotating the final wire by one coordinate before symbol decoding
made every answer wrong. An exact permutation of the ten IDs has no fixed point
here, so the zero is a contract check, not a generic chance-level prediction.

This shows that a single core can be reused when the interfaces agree on the
meaning of every coordinate. The test has a ceiling: one fixed pattern per ID,
noise too small to flip signs, pre-segmented facts, and selection from ten output
forms. It does not measure natural-language parsing, open-ended generation,
recognition of novel fonts, or tolerance of semantic ambiguity. See the
[modality definitions](../../../../docs/experiments/reasoning-modalities.md).

## Measurements

Mean exact accuracy (%) over three seeds. Each seed uses 4,096 distinct test worlds. Reference: `symbol/symbol`.

| Condition | Overall | hop-1 | hop-2 | hop-3 | hop-4 | hop-5 | hop-6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `symbol/symbol` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `image/image` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `image/symbol` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `image/text` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `misaligned/image` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `misaligned/symbol` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `misaligned/text` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `symbol/image` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `symbol/text` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `text/image` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `text/symbol` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| `text/text` | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Paired differences

Seed accuracies (%) in order 0, 1, 2. Δ is condition minus reference in percentage points. The 95% paired intervals describe test-case variation conditional on these fits, not uncertainty across training runs. Counts are pooled across seeds.

| Condition | Seed scores | Δ pp | Interval (pp) | Errors |
|---|---:|---:|---:|---:|
| `symbol/symbol` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `image/image` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `image/symbol` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `image/text` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `misaligned/image` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `misaligned/symbol` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `misaligned/text` | 0.00, 0.00, 0.00 | -100.00 | [-100.00, -100.00] | 12,288 |
| `symbol/image` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `symbol/text` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `text/image` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `text/symbol` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |
| `text/text` | 100.00, 100.00, 100.00 | +0.00 | [+0.00, +0.00] | 0 |

### Fit costs

Elapsed seconds per seed, including validation and selection but excluding data creation, checkpoint transfer and test scoring. These are single observations, not benchmarks.

| Fit | Parameters | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| `in-image` | 2,762 | 0.817 | 0.810 | 1.018 |
| `in-symbol` | 2,762 | 0.967 | 0.807 | 0.821 |
| `in-text` | 2,762 | 0.824 | 0.807 | 0.821 |
| `out-image` | 1,354 | 0.802 | 0.958 | 0.984 |
| `out-symbol` | 1,354 | 0.908 | 0.803 | 0.815 |
| `out-text` | 1,354 | 0.819 | 0.800 | 0.819 |
| `reader` | 100 | 5.855 | 5.101 | 5.054 |

[Protocol and reproduction](../../../../docs/experiments/reasoning.md) · [Plan](plan.json) · [CUDA recovery pilot](pilot.json) · [Raw predictions and fit metadata](results.json) · [Completion digest](complete.json) · [Per-group statistics](summary.json)
