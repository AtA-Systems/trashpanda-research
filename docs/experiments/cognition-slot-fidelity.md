# COG-EXP-012B · Field recovery and slot substitution

[Issue #90](https://github.com/AtA-Systems/trashpanda/issues/90) · [Question and rationale](https://github.com/AtA-Systems/trashpanda/wiki/COG-J-010) · [Parent results](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-012)

## Protocol v1 — prior to scoring

Can the existing readout recover a fact at the expected position? Does the
fact appear elsewhere? Does supplying the correct slots help more than an
unrelated substitution? Finally, does the fixed core use the requested path
when there are two possible terminal nodes?

**Population.** Generate one new diagnostic cohort (seed 12002). Exclude every
M1 and Experiment 12 world with the v12 identity rule. No training, validation
selection, model swaps, adaptive steps, tools, memory or reuse as future test
data. At each depth 2, 4 and 6, take 32 worlds each for ordinary graph chains,
convergent graphs, forked graphs, variable set and variable copy. Balance eight
answers within each condition. Include both M1 templates, each in English and
Spanish. For a fork, ask two questions differing only in the final path label;
the correct destination must change. There are 480 worlds, 576 questions and
1,152 question-template rows. The 96 forks are not 192 independent graphs.

Both fork and convergent graphs have one extra outgoing edge from the penultimate
node, a fresh label and the same number of slots and tokens within a given depth
and template. In the convergent control both edges reach the same node. Forks
add a different destination, defeating the unique-sink shortcut. Both extra-edge
conditions are out of distribution. A solution could still match the last label
without traversing the whole path; failure does not identify a training cause.
Variable depth counts instructions, not necessarily dependent computations.

**Calibration and probes.** For each of the three original seeds verify the
archive SHA, bundle ID and exact weight hash from 12. First read the anchor's
own structured projection back through its frozen field head. Then apply the
same head to English and Spanish pre-mask slot values at reference-valid
positions. Report non-padding target field accuracy (operation, source or LHS,
destination or RHS, edge label, start or target, requested label), multiset
intersection recall per field, ordered fact accuracy, fact multiset recall and
complete exact recovery including padding in active rows. A fact comprises the
first four fields, excluding the query and requested label. Multisets preserve
duplicate counts. A gap between bag and ordered scores suggests a position
problem; missing tuples despite recoverable individual symbols suggests binding
errors. A weak fixed probe cannot establish that an alternative readout could
not recover the information. If reference fact accuracy is below 95% in a group,
flag that probe as unreliable there; report it rather than selecting it away.

**Interventions.** Reuse the eight-step M1 loop and English decoder. Compare
structured input (`anchor`), ordinary English (`natural`) and English with the
reference mask (`matched`). Starting from `matched`, replace the first floor(n/2)
or remaining valid rows with the corresponding structured vectors (`early`,
`late`). Repeat with a cyclic next-world reference within each fixed batch of
16 from the same group, depth and template (`wrong_early`, `wrong_late`).
Never choose positions by the answer. A structured row carries multiple fields,
including the query; these are privileged interventions, not deployable scores.
Odd lengths give the late intervention one more slot. Position in shuffled graph
edges does not denote hop number. Spanish is a readout replication, not a second
answer experiment.

**Analysis.** Primary contrasts within each group: correct substitution minus
`matched`, early and late. Also compare correct versus wrong-world substitutions;
damage from a wrong donor is not evidence of improvement over the unmodified
input. Score exact semantic answers, counting decoder exhaustion as wrong.
Report means over presentations, with world-clustered 95% normal intervals
conditional on the three checkpoints; template, seed and fork repeats are not
independent. Descriptive intervals, no multiplicity adjustment. A meaningful
rescue should improve on both controls, not merely outperform the wrong donor.
Report cells by group/depth/wording/seed. For forks report answer changes and
both queries correct, separately for structured, natural and matched paths.
Always report downstream failures and negative outcomes. Do not equate field
accuracy with the fraction of information the core actually uses.

**Budget and integrity.** Local CPU FP32, one Torch thread, deterministic mode,
60 minutes maximum, zero Colab units. Only device placement is remapped from
CUDA, with the original checkpoint files untouched. No CPU/GPU numerical parity
claim. Compare within this cohort, not across experiments. Abort on nonfinite
state, integrity failure, changed weights, incomplete pairing or timeout. No
partial results or automatic retry. Publish a receipt after all three seeds.

From a recursive checkout with the original private archive paths supplied:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. timeout 3600 \
  python -m scripts.run_slots --output runs/slots-v1 "$A" "$B" "$C"
```
