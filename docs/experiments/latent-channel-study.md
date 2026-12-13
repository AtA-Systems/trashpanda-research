# Memory-free, single-boundary communication study

Status: **superseded, unexecuted design draft**. The user clarified that
interchangeability and its measured deltas—not communication-format advantage—are
the goal. The active study is [interchangeable bits](interchangeable-bits.md).
No GPU research runs were performed under this draft.

## Authorization and resource ceiling

The user authorized **one cumulative four-hour T4 budget** for this experiment.
Setup, authorization, timing pilots, failed attempts, evaluation and profiling all
count. The deadline starts with the first allocation and is never reset by a
replacement runtime. No automatic extension or accelerator upgrade. Preserve
verified partial evidence and stop when the budget expires. Local development and
unit tests precede allocation; no prior experiment budget carries over.

## Question and scope

Does transmitting learned neural representations offer a useful accuracy,
communication-volume or end-to-end compute trade-off compared with transmitting
explicit information, on tasks requiring communication but no persistent memory?

This first study isolates the communication boundary. It must not mix in stored
facts, retrieval, episodic recall, language-generation accuracy or independently
trained-model compatibility. Those are different experiments. A jointly trained
interface is not evidence of general plug-and-play interoperability.

## Proposed controlled setting

Each instance is a new, self-contained graph or variable-program problem. A sender
receives part of the current instance; the receiver receives the remainder and the
query. The sender does **not** receive the query or answer. The union contains all
necessary information, and valid primary instances require information from both
sides. There is no storage between requests or external retrieval corpus.

Splits are by whole generated world, not by query or surface form. Instance IDs,
answers, solver traces and split metadata cannot enter messages. Solutions and
counterfactual answers are computed only by the reference scorer. Familiar and
longer dependency depths are reported separately. Presentation order must vary
independently of depth; do not repeat the previous depth/paraphrase confounding.

## Fairness decision to implement and audit before freezing

A hard token bottleneck must not be called natural language merely because its
learned opaque codes happen to use a tokenizer. Nor should a continuous channel
receive end-to-end gradients while a discrete competitor is left without a viable
training method and then be declared superior.

The proposed first implementation uses a **controlled codec / computation-placement
comparison**:

- A shared architecture consists of an encoder for the sender's partial instance
  and a receiver that combines its encoded message with the receiver's own input.
- **Latent:** the sender runs that encoder and transmits quantized features.
- **Canonical text:** the sender serializes explicit input records into readable
  controlled-language statements. The receiver decodes them and runs the same
  encoder locally before the common receiver network.
- **Structured symbols:** the sender uses a compact, explicit record codec;
  decoding and neural computation follow the same path as the text control.
- **Unconstrained reference:** the same complete inputs are available without a
  wire limit. This must be called a no-wire reference, not a monolithic architecture
  unless an actual separately parameter-matched monolithic model is implemented.

Moving the common encoder across the wire preserves total trainable architecture
and makes all task-training objectives differentiable; explicit-message controls
are not penalized by a learned text generator's errors. They get a deterministic
parser and correct serialization. Encoder computation is still counted, wherever
it runs. End-to-end and receiver-only latency must not be conflated.

**Scope limitation:** this tests representation transport and distributed
computation, not conversations between pretrained LLMs. Fixed text serialization
is not an optimally learned language-summary policy. A gain over verbose text alone
is insufficient: compare with the compact symbolic control and explain whether any
advantage is simply a codec/compression advantage. If this distinction cannot be
maintained in implementation, revise and review the draft before training rather
than describe the result as a pure language-versus-latent experiment.

## Proposed sweep and controls

- Five independent seeds, shared task worlds within each seed across conditions.
- Three predeclared communication limits; candidate limits16/32/64bytes. Confirm
  these exercise meaningful partial/full-information regimes using codec lengths,
  not test accuracy, before freezing.
- Fixed-shape quantized latent packets with declared precision, range, dimensions
  and all scale/header costs counted. No hidden full-precision side channel.
- Text token IDs may be bit-packed against a fixed public vocabulary; also report
  UTF-8 sizes. Symbol packets use an explicit documented bit layout. Include
  lengths, framing and padding in actual byte counts.
- When an explicit-message budget is insufficient, truncate only complete records
  according to a fixed declared rule. Report retained information. Do not silently
  pass omitted fields to the receiver or claim this policy is optimal compression.
- All conditions get the same task-answer training data, optimizer recipe,
  initialization policy and validation-only selection. No extra answer traces or
  externally pretrained weights in one condition only.
- Report active parameters, total training work, measured time, inference work and
  transmitted bytes. Compare under shared budget caps and show the cost frontier;
  matching vector counts to token counts is not a valid bandwidth match.
- A no-message control must expose whether the receiver can solve the task from its
  own input. Wrong-instance/shuffled-message interventions must retain the same
  message dimensions and byte limits.
- Counterfactuals change a sender-side fact while holding receiver input and query
  fixed; rescore with the reference solver. Include answer-changing and
  answer-preserving edits, not only random corruption.

## Decision rules proposed for freezing

Primary evidence is paired accuracy at the same communication cap and comparable
end-to-end compute, not an unqualified overall leaderboard. Report graph/program,
seed, familiar-depth and longer-depth results separately.

A candidate practically useful effect is either:

1. at least5percentage points greater accuracy, with a paired confidence interval
   excluding zero, at comparable active parameters, wire budget and compute; or
2. at least25% less transmitted data or measured end-to-end cost while accuracy is
   within a predeclared2percentage-point noninferiority margin, with uncertainty.

These are proposed engineering decision thresholds, not universal scientific
laws. Success must not rely solely on outperforming an unnecessarily verbose text
codec. Favorable average results must survive seed-level inspection and have
credible longer-depth and counterfactual behavior. No-message/shuffle ablations
establish use of a channel, not superiority over an alternative channel.

Use paired whole-world bootstrap intervals, seed0 and1,000 draws, and report
between-seed variation separately. Preserve repeated queries/counterfactuals within
world clusters. Primary contrasts and treatment of multiple bandwidth comparisons
must be specified before freezing; exploratory comparisons are labeled as such.

## Gates before any research allocation

1. Implement and audit world generation, sender/query isolation and codecs.
2. Test deterministic splits, exact bit packing, maximum payload sizes, parser
   round trips, counterfactual labels, no-message behavior and no hidden inputs.
3. Verify small local overfit/mechanics cases; they are not research outcomes.
4. Fix the exact architecture, training budgets, selection rule, primary contrasts,
   seed list, generator/config/source hashes and report schema in a frozen plan.
5. A GPU pilot uses a separate mechanics seed and reports timing/recovery only.
   Estimate the complete sweep including evaluation/publication against the
   remaining four-hour window. If it does not fit, stop and report infeasibility;
   do not silently drop seeds, conditions or extend the budget.
6. Train the entire frozen comparison before inspecting research test outcomes.
7. Verify durable recovery and collect/hash reports before release, subject to the
   absolute hard stop. Publish negative/incomplete results honestly.

Original M1/comparison reports and their identities remain unchanged. This draft
is not a claim that a fair experiment has already been implemented or executed.
