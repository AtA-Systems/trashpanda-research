# Experiment 14 · P/C and replacement preflight (not a fit lock)

[Design](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-014) · [Issue 100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Calibration contract](cognition-e14a-run.md)

2026-12-16 UTC: the operator clarified that the original **single elapsed window** covers as much of Experiment 14 as feasible, including further phases after successful calibration. Start 2026-12-16 00:52:39 UTC, deadline 2026-12-17 00:52:39 UTC including release. One T4 at most, replacements only after verified loss. Neither this note nor a new phase resets that clock. The running calibration worker stays restricted to training and validation. No automatic worker transition, weight reuse, test access or change to the frozen calibration rules.

## Geometry

Run `python -m scripts.e14_confirmation` from the repository root (stdlib only). `trials(size, blocks, configs)` takes the screened size and the five selected grid indices. Blocks begin at 14000 and stop before data seed 14100; five is a floor, not a precision decision. Within each block schedule P then C, each with a fresh prefix (grid index zero) followed by S/J/J0/M/M+. The same sampler seed and deterministic ordering apply to both endpoints and all arms. S/J continue the stream after their shared prefix. Endpoint-specific keys and stage lengths require separate cosine schedules. No cross-endpoint sharing; charge each fork its full prefix logically. P uses 320,000 presentations per arm, not 20,000 updates at batch 64. C uses the largest complete four-direction block under the pinned cap with ≤1% shortfall. No claim of equal unique examples or identical weights across architecture families.

`checks` adds 10/25/50/75/100% whole-resource marks (first update reaching each fraction of actual exposure or FLOPs) to the calibration cadence and stage saves. The pinned fixed-shape costs are constant across directions within a stage. Marks before a fork belong to the prefix, with text performance unavailable. No intermediate selection.

## Five-block scenarios, not launch forecasts

| Batch | P physical updates | C physical updates | P + C publications | P hours | C hours | Sum hours |
|---|---:|---:|---:|---:|---:|---:|
|16|450,000|771,640|770|13.61|16.99|30.60|
|64|112,500|192,860|440|5.72|6.87|12.59|

Uses single-lane P2 T4 updates, P3 generation (slowest panel as prefix placeholder), 28.46 seconds per publication from one M+ drill, and 60 seconds per job. No calibration time, validation loss overhead, scoring, inference profiling, additional recovery, shutdown, padding or 14D in this table. Recompute `feasibility` with measured per-stage step and full validation seconds, measured publication seconds, actual remaining seconds and an explicit allowance for non-fit work. It adds 12% padding and reserves 180 seconds for release. A positive time check alone cannot authorize a fit. Do not shrink the block count, change batch size, silently omit a resource comparison or substitute an incomplete sweep to fit.

## Separate D ledger

`scripts.e14_replacement_plan.replacements(trials(...))` requires the complete canonical plan. Four fresh refits per C/S parent, seeds 15000 onward, EN/ES encoder then EN/ES decoder. Each component is routed on half of S's post-prefix batches: 33,458 updates at 16 or 8,364 at 64, per role per parent. These are exposure counts, not GPU cost estimates. Profile and fund separately from P/C. Never substitute an earlier system or fit through a partner.

Before any confirmation fit require completed calibration and validation-only precision review, a frozen inference and uncertainty rule, seed and world counts, manifest and parameter/initialization checks, verified worker and recovery locks, endpoint and replacement scope, and a feasible full budget. No test outputs before the locks. If time is short, report incomplete work rather than weaken the comparison.
