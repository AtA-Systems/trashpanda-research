# Cognitive core research — report index

[Current roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap) · [Research journal](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Journal)

Each experiment has its own Markdown report. For experiments 1–11 and 10B–10D,
the same directory contains the raw results, statistics and run metadata.

**COG-MS-001 is complete** (prototype and comparison). The studies below are supplementary research, not evidence of readiness for `main`. [COG-MS-002 starts with a proposed interface study](../../docs/experiments/cognition-interface-fidelity.md).

## Interchangeable components

1. [Replacing one component at a time](interchangeable-bits/RESULTS.md)
2. [Swapping architectures](swaps/architecture/RESULTS.md)
3. [Replacing the reasoning core](swaps/core/RESULTS.md)
4. [Generalizing to unfamiliar attribute combinations](swaps/composition/RESULTS.md)
5. [Learned dictionaries and explicit alignment](swaps/learned/RESULTS.md)
6. [Translating meanings never paired during alignment](swaps/transfer/RESULTS.md)

## Reasoning and tool use

- [7 · Isolating multi-step reasoning](reasoning/isolation/RESULTS.md)
- [8 · Swapping input and output modalities](reasoning/modalities/RESULTS.md)
- [9 · Upgrading only the core](reasoning/upgrade/RESULTS.md)
- [10 · Two-step tool calling](reasoning/tools/RESULTS.md)
- [10B · Learned stopping and tool routing](reasoning/autonomy/RESULTS.md)
- [10C · Goal-directed tool selection](reasoning/planning/RESULTS.md)
- [10D · Predicting consequences before acting](reasoning/lookahead/RESULTS.md)
- [11 · Separate versus end-to-end training](reasoning/monolith/RESULTS.md)

## Earlier work and overviews

- [Milestone 1: modular prototype](milestone-1/README.md)
- [Three-seed causal language model comparison](comparison/RESULTS.md)
- [Component swap overview](swaps/README.md)
- [Reasoning and tool use overview](reasoning/README.md)
