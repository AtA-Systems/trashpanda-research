# COG-EXP-012 · Language interface fidelity

[Question COG-RQ-006](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Questions) · [Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [Design discussion](https://github.com/AtA-Systems/trashpanda/discussions/86) · [M1 evidence](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results)

**Review candidate v1, not execution approval.** Opening diagnostic for COG-MS-002.
No fitting, adaptation or checkpoint selection. The [candidate manifest](../../reports/cognition/interface-fidelity/candidate.json)
identifies the inputs and splits, not experimental results. No model has been
scored on either split as part of design work.

## Question

M1 scored 73.25% with structured input versus 55.75% with learned English
input and English output. That aggregate included memory tasks. It also mixed
depth with phrasing. Does a gap persist for the **same** new questions, with
one fixed core and decoder, after separating task, operation, depth and wording?
Do not compare the magnitude directly with the original aggregate.

## Paired evaluation population

Use the archived M1 generator and grammar, seed 12001, with rejection sampling.
Reconstruct all three original data releases and verify their manifest and file
hashes before generating anything. Exclude the union of all their worlds across
train, validation and test. Never consult M1 predictions for sampling. Identify
worlds by graph edge set (ignore order, start and query) or ordered variable
instructions (ignore target). Exclude repeats within and across new splits.
These are new labeled worlds, not necessarily new abstract graph structures.

- Depth 2–7: graph hops or variable **instruction count**, not necessarily
  causal dependency depth. Depths 2–4 were in M1 training; 5–7 were not.
  Across seeds M1 training already used all 64 one-step variable worlds.
  At eight hops the M1 graph construction always returns to its starting node.
  Exclude both endpoints from both tasks rather than mixing different supports.
- For each world render both M1 templates in both languages. Template 0 was
  used in training; 1 was withheld from training but used in M1 testing. These
  are controlled wording changes, not unseen languages or free-form prose.
  Invert all four renderings to the original task and verify tokenizer coverage
  against every training vocabulary. No split-specific language or answer keys.
- For each depth and split balance all eight correct answers. Per answer take
  4 validation / 32 test graph worlds; for variables take 2 / 16 **per** final
  operation writing the queried variable (`set` or `copy`). This deliberately
  reweights M1. A correct response may still exploit shortcuts, particularly
  when only one distinct value occurs. No claim of general reasoning follows.

| Split | Graph worlds | Variable worlds | World × template rows | EN/ES input strings |
|---|---:|---:|---:|---:|
| Validation | 192 | 192 | 768 | 1,536 |
| Test | 1,536 | 1,536 | 6,144 | 12,288 |

## Interventions

Use the final M1 bundles for seeds 0, 1 and 2 in that order. Each seed sees the
same fixture. Never exchange modules between seeds. Use eval mode, FP32, fixed
eight recurrent steps, no memory, retrieval, tools or adaptive halting. Verify
identical model hashes before and after each split. Decode each path through
both unchanged language decoders. An exhausted decoder counts as wrong.

| Paths per row | What changes |
|---|---|
| `structured`, `en`, `es` | Anchor projection of task fields versus learned text encoding. Same facts, but the anchor receives privileged segmentation, roles, ordering and validity, not the executed answer. |
| `en_mask`, `es_mask` | Replace only the validity mask, using the full **pre-mask** values at the M1 positional alignment targets. This cannot repair a learned permutation. |
| Three `_shuffle` paths | Rotate the corresponding complete input by one within each randomly ordered batch of 16 matched on task, operation, depth and template. No self-donors. Answers may coincide. |
| Three `_bypass` paths | Feed the normalized pooled input repeated over answer slots into the decoder, without the core. This is a specific shortcut check, not a trained alternative. |
| `answer` | Give the decoder the gold answer projection directly. This is privileged and does not test whether the core produces decoder-compatible slots. |

The structured and answer controls repeat across templates for pairing, not as
independent samples. Mask differences alone do not establish causal loss. A gain
from restoring reference masks is stronger evidence. Persist donor IDs, decoded
text or exhaustion, and mask disagreement counts; no success-only filtering.

## Analysis and decision

Primary: semantic accuracy of learned English minus structured input, English
output, **separately for graph and variables**. Pair within each world, template
and seed. Average equally over both templates and all three seeds, then worlds.
Report 95% normal intervals using worlds as the independent units, conditional
on these three checkpoints. Also report each seed. No pooling seeds as independent
worlds. At 1,536 worlds per task a paired variable bounded by ±1 has a worst-case
nominal half-width of about 5 percentage points. This is a precision calculation,
not a power guarantee or universal quality target.

Secondary: held-out minus familiar change in the paired gap. Report raw exact,
semantic correctness, exhaustion and mask errors by task, operation, depth,
template, seed, path and output language. Intervals are descriptive, not adjusted
for multiple comparisons. Entity/value answers have identical token spellings
in both languages: decoder controls do not demonstrate translation fluency.

Use ±5 pp as a **proposed triage margin** (one additional error in 20; near the
worst-case nominal precision), not a product threshold. A task interval wholly
below −5 pp motivates input work. Inspect the template interaction and mask rescue
before attributing a mechanism. If both inputs struggle, check direct answer
performance before blaming the core. If the two task intervals are contained
within the margin and the controls support input dependence, consider Experiment
13. Report exceptions by depth and language. An interval crossing a boundary,
large seed disagreement or successful shortcut controls requires diagnosis,
not a forced decision. Do not select a favorable subset or revise the margin
after seeing outputs.

## Verification and execution boundary

From a [recursive research checkout](../../README.md), with the environment active:

```sh
python -m pytest -q tests/test_fidelity_*.py
PYTHONPATH=src:. python -m scripts.fidelity.preflight
# Optional offline integrity check on three already restored bundle directories:
PYTHONPATH=src:. python -m scripts.fidelity.preflight --checkpoints SEED0 SEED1 SEED2
```

The preflight neither restores nor scores a model. Reproduction requires the
owner-held M1 archives, not just public reports. Verify each archive SHA-256
before extraction and each extracted artifact ID against the candidate.
Absent or mismatched checkpoints block execution; do not substitute new models.

Proposed execution ceiling: one T4, 60 minutes total including restoration,
validation and release, no training, no automatic restart. First verify all three
bundles and run validation mechanics for all seeds. Verify the deadline and
remaining budget before scoring the test split once. Stop on integrity failure,
nonfinite outputs, changed weights, incomplete pairing or insufficient time.
Retain failed attempts and record elapsed time, compute units and environment;
never report a partial test as complete. Before execution, separately approve
costs, pin the final runner, environment, source and input digests and enforce
one external session deadline including shutdown. Changing the design requires
a new version, not silently replacing evidence.
