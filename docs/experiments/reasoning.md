# Encoder → reasoning core → decoder: experiments 7–11

These are five separately seeded, separately trained experiments. Each has a
frozen plan, fresh-process restart pilot, independent checkpoints, paired test
predictions and a report. No experiment takes models or outcomes from another.
They do not use persistent model memory. The [tool study](reasoning-tools.md)
uses a stateless calculator and a private lookup function scoped to one example.

## The route task (7, 8, 9 and 11)

A case supplies ten shuffled successor facts forming one directed ten-node cycle,
a starting node, and the requested hop count. Example: if the edges include
`F → C`, `C → H`, `H → B`, then from F the three-hop answer is B. The goal is
the exact terminal identity, not a binary comparison. Canonicalize rotations
by first generating the cycle from node 0. Reject previously sampled cycles
across train (4,096), validation (1,024) and test (4,096) **within each seed**.
Start and fact order are randomized. Neither node IDs nor individual edges are
novel by design. The short-training arms use 1–3 hops in training and validation.
Test includes depths 1–6, cycling through them by row. Rows are shuffled by random
world generation; row index is not a model input. The answer is never the start
for these lengths. In a valid cycle a one-read predictor is necessarily wrong
beyond hop one. This is a structural control, not a strong general baseline.

- **Input encoder:** classify one noisy 32-coordinate token at a time, using a
  width-64 ReLU MLP trained only on local identity labels. It has no access to
  other tokens, connectivity, length or answer during classification. The frozen
  symbol codebook is shared within a study. Noise never flips clean bit signs.
- **Core:** consumes ten ordered (key, value) pairs and the start, each a ten-way
  soft categorical vector. A separate unary mask supplies the requested number
  of active steps. At each step the current state `q` selects a mixture of edge
  values via `softmax(12 q W Kᵀ) V`, using one learned 10×10 matrix W shared over
  all six steps. Inactive steps retain the prior state. The standalone core is
  supervised on final node identity using exact categorical inputs and negative
  log likelihood; it gets no example trajectories or learned partners' outputs.
- **Output decoder:** a separately trained width-64 ReLU MLP maps one answer vector
  to a surface class. It cannot see the input, question, length or graph. It trains
  on isolated canonical IDs. The evaluator converts the chosen form back to a
  node for exact scoring.

The architecture **supplies** structured fields, the attention loop, relation
orientation and the step count. Only the matching rule is learned inside the
recurrent reader. This isolates where multi-step information is combined; it
does not test autonomous discovery of a traversal algorithm, choosing when to
stop, unrestricted language or general reasoning.

## Separate contrasts

### 7. Isolation (`isolation`)

Does the recurrent pipeline answer 4–6-hop questions after short training? Compare
against one read, removing facts, scrambling value-to-key bindings, passing through
the start without the core, and shifting final answers between cases. A cyclic
reordering of complete facts should leave predictions unchanged. Also evaluate
canonical inputs with direct argmax, a zero answer, and a fixed identity matrix
in place of W. A successful identity reader means the scaffold plus symbol
matching suffices; do not credit that behavior solely to learned reasoning.

### 8. Surface replacement (`modalities`)

Use one frozen reader per replicate and cross three independent encoders with
three independent decoders. See [the protocol](reasoning-modalities.md). The
`misaligned` controls rotate the answer coordinates by one before symbol decoding.
Inputs are already segmented tokens. Output is selection, not text/image generation.

### 9. Core upgrade (`upgrade`)

Freeze the same learned endpoints and substitute the recurrent reader for a
flattened 220→96→96→10 ReLU MLP trained on the same canonical facts, targets,
batch order and 800-update budget. The MLP has more parameters, but lacks the
reader's fact-order invariance and iteration. Report the substitution, not a
causal effect of parameter count. Also measure the flat model directly on clean
inputs, cap the trained recurrent reader at three reads, and train a separate
reader with 1–6-hop targets on the same worlds. Only this last comparison
includes longer questions in training. Do not score it as extrapolation.

### 10. Tool-using multi-task core (`tools`)

See the [tool protocol](reasoning-tools.md). Real calls execute on the input
case's table or digits. Two calls are mandatory; the learned choice is the tool
and its arguments. The stored `calls` and `returns` permit replay. Exact ordered
call diagnostics are correctness flags, not separate answers. The direct predictor
lacks access to private table contents, so the lookup comparison is not an
equal-information contest. The pure arithmetic task does not have this asymmetry.

### 11. End-to-end comparison (`monolith`)

Compare independent stage supervision against one **jointly trained network**
with identical initial weights, parameter count, categorical bottlenecks, graph
operator, question distribution and inference computation. Only the final surface
answer is supervised in the latter. A second end-to-end baseline (`continuous`)
replaces categorical codes with unit-length vectors and uses a residual similarity
query `q + q W` instead of `q W`. Its prior favors matching identical keys, but it
gets no intermediate labels. It tests sensitivity to the monolithic design.

Each system uses 1,600 total AdamW steps per seed: 400 + 800 + 400 vs 1,600
full-graph updates. Steps are **not** FLOP matched: a modular perception update
classifies one token per batch element; an end-to-end update sees 21. Compare
per-stage synchronized elapsed fit times, not GPU allocation time. Each includes
initialization, forward/backward, validation and weight selection, not data
creation, durable transfer or scoring. CUDA peak allocated bytes are process-level
peaks per fit, not additive. Timings are descriptive; execution order is fixed.
Neither label costs, compute nor tuning budgets are interchangeable. There is no
claim that all monolithic networks are represented by these baselines.

## Common execution and scoring

- Three independent seeds 0–2 per study. Source, split hashes, hypotheses and
  budgets in `reports/cognition/reasoning/STUDY/plan.json` were frozen before
  research training. All studies share one absolute four-hour T4 ceiling including
  pilots, failures and verification; never extend it on restart.
- Each pilot uses seed 97 and tests four uninterrupted updates versus two,
  publication, fresh-process reload and two more for **every model**. Check
  weights, selection history, optimizer and step with rtol 1e-5, atol 1e-6.
  Research checkpoints are one verified bundle per completed seed. Finish all
  three seeds in a study before evaluating any of that study's test predictions.
- AdamW, LR .003, zero decay, batch 128 sampled with replacement by seed and
  update, gradient clipping at norm 1. Each fit selects its own earliest minimum
  validation loss every 100 updates. No test-set calibration or partner-specific
  tuning. Selection histories and selected weight hashes accompany predictions.
- Report mean exact accuracy with equal seed weights, each seed separately, by
  hop or program and overall. Percentage-point differences are condition minus
  the stated reference. Resample paired correctness differences within each seed
  and group (4,000 multinomial draws, RNG 0). Intervals are pointwise descriptive
  95% bootstrap intervals conditional on the fitted systems, not simultaneous,
  not over future models, and not proof of equivalence at a ceiling.

### Reproduce one study

Use a T4 with the frozen PyTorch build and a fresh, durable, single-writer output
directory. Set `DEADLINE` once to the authorized Unix stop time. The supervisor
must enforce it independently. The three commands run in separate processes.
Omit `--directory` only when using the [stream controller](interchangeable-bits.md).

```sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
name=isolation  # or modalities, upgrade, tools, monolith
plan=reports/cognition/reasoning/$name/plan.json
sha=$(sha256sum "$plan" | cut -d' ' -f1)
out=runs/replication/reasoning/$name
for phase in initial resume research; do
  python -m scripts.reasoning.run "$phase" "$name" --plan "$plan" --sha256 "$sha" \
    --directory "$out" --deadline "${DEADLINE:?set authorized deadline}"
done
python -m scripts.reasoning.stats --raw "$out/results.json" --output "$out/summary.json"
```

[Measurements and raw artifacts for all five studies](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Reasoning-Studies)
