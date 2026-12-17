# Cognitive core research — report index

[Current roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap) · [Research journal](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Journal)

The Wiki links below explain the findings. Evidence directories include protocols, measurements and run metadata. The 14E–H release contains aggregate results, not private panels, per-world masks or checkpoints. The original comparison report is retained here because its digest is part of the publication manifest.

**COG-MS-001 is complete** (prototype and comparison). The studies below are supplementary research, not evidence of readiness for `main`. COG-MS-002 opened with an evaluation of the original M1 checkpoints.

## Integrated language proof of concept

**[COG-MS-002 · Complete within scope](ms2/)** — integrated bilingual generation and demonstrated single replacements, not reliable first-attempt manufacture. [Wiki decision](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-002-Results).

- [12 · Language interface fidelity](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-012) · [Protocol and execution](../../docs/experiments/cognition-interface-execution.md) · [Evidence and replay](interface-fidelity/)
- [13B2 · Fresh structured baseline](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013B2) · [Training and separate fixed-budget evaluation](query-roles-redo/)
- [13D · Independent bilingual integration](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013D) · [Protocol](../../docs/experiments/cognition-d13.md) · [Evidence and replay](d13/)

- [14A · Calibration](e14a/calibration.md) · [14B–D · Matched-resource comparisons and single swaps](e14pc/)
- [14E · Encoder diagnostics and refits](e14e/) · [14F · Prospective replacement failure](e14f/results.md)
- [14G · Slot interventions](e14g/) and [short repairs](e14g/repair.md) · [14H · Extended training and failed exact replay](e14h/)

## Interchangeable components

1. [Replacing one component at a time](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-001) · [Evidence](interchangeable-bits/)
2. [Swapping architectures](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-002) · [Evidence](swaps/architecture/)
3. [Replacing the reasoning core](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-003) · [Evidence](swaps/core/)
4. [Generalizing to unfamiliar attribute combinations](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-004) · [Evidence](swaps/composition/)
5. [Learned dictionaries and explicit alignment](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-005) · [Evidence](swaps/learned/)
6. [Translating meanings never paired during alignment](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-006) · [Evidence](swaps/transfer/)

## Reasoning and tool use

- [7 · Isolating multi-step reasoning](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-007) · [Evidence](reasoning/isolation/)
- [8 · Swapping input and output modalities](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-008) · [Evidence](reasoning/modalities/)
- [9 · Upgrading only the core](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-009) · [Evidence](reasoning/upgrade/)
- [10 · Two-step tool calling](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010) · [Evidence](reasoning/tools/)
- [10B · Learned stopping and tool routing](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010B) · [Evidence](reasoning/autonomy/)
- [10C · Goal-directed tool selection](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010C) · [Evidence](reasoning/planning/)
- [10D · Predicting consequences before acting](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-010D) · [Evidence](reasoning/lookahead/)
- [11 · Separate versus end-to-end training](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-011) · [Evidence](reasoning/monolith/)

## Earlier work and overviews

- [Milestone 1: modular prototype](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Results) · [Evidence](milestone-1/)
- [Three-seed causal language model comparison](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Comparison) · [Evidence](comparison/)
- [Component swap overview](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Component-Studies)
- [Reasoning and tool use overview](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Reasoning-Studies)
