# COG-EXP-012 · Language interface fidelity (proposal)

[Question COG-RQ-006](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Questions) · [Issue #81](https://github.com/AtA-Systems/trashpanda/issues/81) · [M1 evidence](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results)

**Status: design for review.** Not a frozen protocol or training authorization.
This is the opening study for COG-MS-002, not an amendment to the M1 results.

## Question and competing explanations

The M1 structured-input → English path scored 73.25%, versus 55.75% with
learned English input. The scaffold has extra structure. Depth and wording
were also partly confounded. Does a gap persist on matched questions when we
hold the core, decoder, reasoning depth and available information fixed?

1. **Input fidelity:** learned slot values, ordering or masks lose task information.
2. **Distribution shift:** wording or task mix explains much of the aggregate gap.
3. **Downstream limits:** even correct input slots do not produce a usable answer.

## Smallest informative comparison

- Use new, versioned graph and variable worlds. Keep a world, its translations
  and all paraphrases in one split. Cross depth with wording, including familiar
  and held-out templates. Check equal semantics, vocabulary coverage, leakage,
  determinism and stratum counts before fitting. No persistent memory or tools.
- Compare structured input, learned English and learned Spanish for paired
  cases, holding the same core and English decoder fixed. Repeat with Spanish
  output separately. No partner-specific fine-tuning. Verify unchanged weight
  hashes. Use a fixed recurrence budget, not a learned stopping comparison.
- Diagnose mask versus slot errors by supplying reference masks only where
  alignment is defined. Compare direct reference answer slots through each
  decoder. Label all privileged inputs as diagnostics, not deployable results.
  Include shuffled input and core bypass to check for shortcuts.
- Primary contrast proposed: semantic exact-match difference, learned English
  minus structured input with English output, reported separately by task.
  Also publish per-language, depth, template and seed results, paired intervals
  clustered by world, raw exact match, decode failures and mask errors.

## Decision after review

If the gap concentrates in the input path, test that boundary before scaling.
If both paths struggle, use the answer-slot control to separate core and output
failures. If the gap is small across relevant strata, move to generated answers
in Experiment 13. Report ambiguity rather than declaring a winner on aggregates.

Before execution, resolve checkpoint availability, matched-information limitations,
stratum sizes, margins and uncertainty, resource limits and stopping rules.
Review and freeze the protocol, source and split hashes, seeds, costs, selection
and analysis plan before spending compute. Do not select on the M1 test cases.
