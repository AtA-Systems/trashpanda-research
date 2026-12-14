# First interchangeable-bits experiment

[Completed v2 results and comparison matrix](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-001)

## Scope and question

This replaces the unexecuted channel-advantage draft. The objective is **independent
replacement with a measured delta**, not superiority over text, symbols or a
monolithic model. No memory, retrieval, language-generation or multi-agent problem
splitting is included.

Start with two small learned pieces:

1. An **encoder** maps two noisy observations into two16-dimensional latent slots.
2. A **task decoder** reads those slots and predicts whether the first represented
   value is less than, equal to, or greater than the second.

Values are0–7. Observations are fixed16-dimensional sensory prototypes plus fresh
bounded noise. All semantic value pairs may occur in training; test inputs are
fresh noisy examples. This is deliberately a simple **interface experiment**, not
a test of new concepts, general reasoning, natural language or unseen arithmetic.
There is no core module or adapter in this first experiment.

## Shared contract, independent training

The wire is an ordered pair of16-dimensional FP32 vectors:128bytes/example.
Each value has a fixed, dense orthonormal semantic anchor. The codebook, order,
dtype and slot shape define the interface identity. The sensory codebook differs
from the latent codebook. No labels, instance IDs or task answers are passed beside
the vectors.

- Each encoder trains only to reconstruct these anchors from noisy observations.
  It never trains against a learned decoder or comparison-task labels.
- Each decoder trains only on canonical anchors with fixed bounded jitter and
  comparison labels. It never sees outputs from a learned encoder during training
  or validation.
- Both roles share a semantic specification. They are independently optimized,
  **not semantically unaligned**. This is engineered interoperability, not an
  emergent protocol or arbitrary pretrained-model compatibility.

Five implementations per role use hidden widths64/32/48/80/96, two Tanh hidden
layers, and distinct initialization/data seeds. Width variation is intentional;
these are five implementations, not five identical-architecture replications.
The fixed reference is E0/D0 (both width64), chosen before test outcomes.

## Frozen comparison

Evaluate all25 shared-contract combinations on the exact same4,096 test instances.
All components finish training before test evaluation. Primary replacements are
E1–E4/D0 and E0/D1–D4; the remaining cross-combinations are secondary. Even the
reference components were not jointly trained together.

Selection is independent per component: minimum validation MSE for encoders and
minimum validation cross-entropy on canonical wires for decoders, earliest tie.
There is no pipeline-accuracy-based selection or partner-specific calibration.

- Encoder seeds0–4; decoder seeds100–104.
- Training2,048 examples/component; validation512; test seed88001.
- Fixed800 encoder or1,200 decoder updates, batch128, AdamW learning rate0.003,
  weight decay0, default betas, gradient norm clip1, no dropout/scheduler.
- Validate and persist every 100 updates. Each recovery bundle includes the selected best weights. Verify the new bundle and its manifest before removing its predecessor.
- Twelve components total: five per primary role plus one private-basis negative
  control per role. Optimizer/data-cursor recovery is verified before research.

## Controls

- **Sham replacement:** reloading the identical encoder must produce identical
  latent outputs.
- **Zero and wrong-example messages:** quantify task accuracy without useful
  information from the encoder.
- **Private-basis pair:** independently train one additional encoder/decoder under
  the same alternative dense basis. Its own pairing should be assessed on absolute
  quality, not assumed successful.
- Cross that private component with the public-basis reference: the normal loader
  must reject the semantic-contract mismatch even though tensor shapes match.
  Forced evaluations are explicitly labeled diagnostics, never valid swaps. This
  separates shape compatibility from shared meaning.

## Results and interpretation

Report absolute accuracy, error counts and the full25-pair matrix. For every
replacement, report paired accuracy change from E0/D0, harmful versus beneficial
prediction changes, and uncertainty over the shared test cases. Report the
reference's absolute quality prominently: a tiny delta from a poor reference is
not evidence of useful replacement.

Also report parameter counts, dense multiply-add estimates, measured end-to-end
forward latency at the same batch size128, wire bytes, and their deltas. Latency is
same-device batched computation, not network latency. Replacing a component may
cost more or less; an advantage is not required. No arbitrary quality pass/fail
threshold is introduced on the user's behalf: **the delta is the result**.

Use paired whole-instance bootstrap intervals (seed0,1,000draws). Shared components
mean the25 pairings are not independent research replications. Intervals are
pointwise descriptive, not a claim about arbitrary unseen model families. A zero
observed error or bootstrap interval does not prove zero population risk.

A favorable result establishes that these separately trained components can be
substituted under this shared anchor contract on this task distribution. It does
not establish compatibility without a semantic contract, interoperability of
pretrained LLMs, third-component/core replacement, adaptation cost, or general
reasoning. Those can be layered in later.

## Reproducibility and execution gates

The original mount-based `reports/cognition/interchangeable-bits/plan.json` was
not executed. The revised [plan](../../reports/cognition/interchangeable-bits/plan-v2.json)
changes the storage protocol, source manifest, plan version and time budget only.
Component specifications, split hashes, training, selection and evaluation remain
unchanged. The workers check the plan file digest, source hashes, T4 model and
PyTorch version. Data generated with integer RNG and dyadic noise is hashed
byte-for-byte before use.

**Execution order.** Run `scripts.interchangeable_bits_pilot` as a module twice,
first `--phase initial` and then `--phase resume` in a fresh process. Both take
`--plan PATH --plan-sha256 SHA256 --root WORK`. Seed 97 checks uninterrupted
4 updates against 2/save/restore/2 for both roles, including optimizer state and
selected weights (rtol 1e-5, atol 1e-6). It also times 100 updates at the largest
width. The pilot neither reports research quality nor tunes hyperparameters.

Run `python -m scripts.interchangeable_bits run` with the same plan arguments,
`--device cuda` and `--deadline UNIX_SECONDS`. The v2 allocation has a new
**two-hour total T4 ceiling**, including setup, pilots, failures and evaluation.
Do not reset its deadline on restart or upgrade the GPU. The launch estimate
uses 3× extrapolated pilot time plus 2,400 seconds for publication and 900 for
evaluation. A controller must enforce the deadline independently and release
the runtime once the reports are verified. Use one CPU thread, strict deterministic
algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

**Controller contract.** `scripts/interchangeable_bits_store.py` exchanges one
newline-delimited JSON request/response at a time. Workers write `STORE ` followed
by a request on stdout; progress goes to stderr. Use a dedicated namespace per
plan. No filesystem mount or cloud credentials are needed on the worker.

- `get` with `component` returns `{"ok":true,"data":null}` only if absent;
  otherwise return `ok:true`, base64 `data` and its hex `sha256` on stdin.
- `put` adds `generation`, `data` and `sha256` to the request. Verify the bytes,
  durably publish and read back the object and manifest, then return `ok:true`
  and the matching `sha256`. Reject stale or conflicting writes. The pilot and
  reports use generation 1; component generations are optimizer steps.
- Keep one committed bundle per component. Publish `results` before `complete`;
  check the marker's `results_sha256` against the exact downloaded bytes before
  running `python -m scripts.interchangeable_bits_summary --raw FILE --output FILE`.
  A restart reuses committed results rather than evaluating again.

See `tests/test_interchangeable_bits.py` for a simulated controller and interrupted
acknowledgements. The prior text/symbol/bandwidth comparison is not part of this study.
