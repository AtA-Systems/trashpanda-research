# First interchangeable-bits experiment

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
- Validate/persist every100updates; retain two receipt-verified recovery boundaries.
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

Implementation: `scripts/interchangeable_bits.py`; fresh-process CUDA/Drive pilot:
`scripts/interchangeable_bits_pilot.py`. Source/config/data hashes are recorded in
`reports/cognition/interchangeable-bits/plan.json` before research training. Tensor
values are generated with integer RNG and dyadic noise, then hashed byte-for-byte.
GPU execution refuses source/data/hardware mismatches.

A separate seed97 pilot checks uninterrupted4updates versus2/save/Drive/fresh
process/2 for both roles, including optimizer and selected weights, at declared
rtol1e-5/atol1e-6. It also times100updates at the largest hidden width. It does not
report research quality or change hyperparameters. A conservative full-study
estimate adds3×timed training,2,400seconds publication allowance and900seconds
evaluation allowance; reject launch if this does not fit the remaining budget.

The authorized ceiling is **four hours total on T4**, including setup, consent,
pilots, failures and evaluation. Start one deadline at the first allocation;
never reset it for a replacement. No automatic extension or upgrade. A supervisor
and endpoint-scoped stop enforce the deadline. Keep checkpoints on Drive; download
only verified reports/logs. Stop at the deadline even if results are incomplete.

Earlier experiments and their frozen reports remain unchanged. The prior
text/symbol/bandwidth comparison has not run and is not part of this study.
