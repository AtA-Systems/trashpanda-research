# 14H — Can a flagged encoder finish learning?

**Proposal v1 · validation only · no execution approval.** The deployable question is whether one bounded full-encoder extension, triggered solely by the existing local certificate, can rescue all three original failures. It is not whether a sufficiently long search can find a successful checkpoint. Keep the representation, loss, component boundaries, certificate and partners fixed. No new repair tricks in this study.

## Evidence and interpretation

In the 30 matched fresh 14E seeds, 26 baseline and 24 stable encoders certified at tick 10,864; 30 and 30 certified at 19,228. Use each record's tick, not its list position (the restore drill adds a check). At 14,000 the two stable Spanish challenge **retrainings** still had peak slot MSE 0.41481 and 0.39044; both ended below 0.0004. These were not continuations from failed terminals. 14F-17108's training-history validation loss went 0.02156 → 0.00264 → 0.00216 → 0.00190 from 10,864 onward. Its terminal certificate mean was 0.001536, a different reduction. Do not splice the two curves. G1 localized the functional defects. G2, including 1,024 fresh-optimizer cosine updates on the entire encoder, rescued 0/3 in each arm while preserving all three forced controls per arm.

Late improvement is real; a heavy-tailed distribution, an eventual escape for every seed, an exact escape tick, and a causal effect of decay are not established. A route tick is not an update. Ticks 2,500 → 10,864 → 19,228 mean 0 → 4,182 → 8,364 actual encoder updates. The 14F stable hold ends at tick 15,882. Its 14,000 checkpoint is before decay; the 14D cosine runs were **already decaying** at that tick.

## Roster and eligibility

Replay the frozen G1 eligibility decision, not an updated screen. Require the same three targets and all 17 unchanged passes. The latter incur **zero** new updates and retain their G1 CPU measurements; do not claim a fresh control cohort. No G2 outputs become starting weights. All treatments train the entire original text encoder, including all queries. Slots are diagnostic, never training hints.

| Source | Parent | Language | Diagnostic row (zero-based) | Route / deck seed |
|---|---|---|---:|---:|
| 14D-15001 | C-b64-14000-0-S | ES | 1 | 114000 / 115001 |
| 14D-15009 | C-b64-14002-0-S | ES | 1 | 114002 / 115009 |
| 14F-refit-17108 | 14F-17002-S | EN | 17 | 117002 / 117108 |

Before allocation verify the original terminal and tick-14,000 training receipts, SHA-256, model layout, tokenizer, initial parent and Anchor bindings, AdamW configuration, parameter names and clocks, sampler and RNG state, and original history prefix. Use original serializers and independent module hashes. The code schedules all six boundaries; actual availability, preservation and device compatibility remain **unverified**. Missing early saves or incompatible state → stop for review, never recreate an origin or drop an arm. No historical tests, test generators, replacement decoders or membership ledgers. Only the pinned non-test pools. Record exact source and environment pins before dispatch.

## Matched forks

Each row below is run once on each source in table order, independently from the named original. No warm starts from another arm. The first four are a 2×2 design: optimizer state × schedule, holding every subsequent example and the update budget fixed. Each costs 8,364 new updates. The original failed terminal is the zero-extension reference, not a new job.

| Arm | Start tick | AdamW | Learning rate | Role |
|---|---:|---|---|---|
| **keep-hold** | 19,228 | restore moments and step | reheat, hold, decay | **sole primary** |
| keep-cosine | 19,228 | restore | reheat, cosine | schedule comparison |
| fresh-hold | 19,228 | new moments and step | reheat, hold, decay | state comparison |
| fresh-cosine | 19,228 | new | reheat, cosine | interaction comparison |
| early-hold | 14,000 | restore | peak through old terminal, then hold and decay | diagnostic prevention fork |

Define relative physical update n = 0 at the old training horizon, **not** at the start of the earlier fork. Terminal forks reheat from zero to 0.0003 linearly over n=1…64. Hold arms stay at peak to n=6,691; cosine arms begin decay after 64. For n>k use peak × [1+cos(π(n−k)/(8,364−k))]/2, k=6,691 or 64. All finish at zero. Early-hold runs n=−2,613…8,364 inclusive; no reheat, peak to 6,691 then the identical hold-arm tail. Compare its n=0 to the actual original terminal at **equal total examples**. After that, it tests the whole alternative path, not an isolated effect of earlier decay. It is not a terminal repair and cannot win the primary decision. The four terminal arms separate sustained rate from optimizer reset, but a longer decaying schedule changes the rate path too; no claim of a pure time effect. G2 used a different deck and schedule and is context, not a matched short arm.

Continue `e14_refit._Replay` from each saved state with the original route seed and deck, including skipped routes. No new seeds. Batch 64, eight A/B pairs per task, original language and rendering. Check replay against index-only reconstruction and compare ordered batch digests for the entire common suffix across all five arms. For early-hold verify the prefix reaches the original terminal sampler state. Last route tick 35,956 (16,728 total physical updates since initial manufacture). Use the original per-study local objective and update implementation, only overriding the stated LR and optimizer reset. Anchor frozen; no decoder, Core or integration gradients. AdamW β=(0.9,0.999), ε=1e-8, weight decay .01, foreach=False, norm clip 1. Deterministic FP32 math SDPA. Fresh means reset AdamW **only**; preserve sampler, model and RNG. Use optimizer-step counts, not routing ticks, for the new schedule and diagnostics.

## Observation and decision

Use 14G S (first 32 validation worlds/task, A/B) for monitoring. Measure S at origin, n=0, 64, every 256 updates relative to 0 inside the arm, 4,182, 6,691 and 8,364; deduplicate. Record mean loss, per-task loss and 32 validity counts/errors and valid-row MSEs, peak and identity, interval train loss, gradient norm before clipping, actual LR, elapsed time and updates. Record label-group MSE for the diagnostic row on branching S, including all eight labels with denominators and missing groups. No feedback except the original pre-study trigger. **Do not stop early, adjust rates or select a checkpoint using these curves.**

Report the first observed certificate pass and first pass sustained for three consecutive observations, relapses and terminal status. For early-hold report pre-horizon passes separately. Bound observed transitions by adjacent observations, not exact step estimates. Report no observed crossing by the horizon as right-censored; do not infer a permanent trap or fit a tail law. Inspect per-slot curves to distinguish movement in the original defect from a shift to another worst row. Do not pool the 15 correlated trajectories as independent trials.

Save and externally verify at n=4,182 and 8,364 plus n=0 for early-hold. Seal all fits before repaired V evaluation. Use `e14g_audit.evaluate(..., row_only=False)` on independently reloaded terminals and frozen partners. Require exact terminal S replay. Use the remaining 96 validation worlds/task for V, not just the first 32; preserve genuine edits descriptively. Independently reconstruct local metrics and paired transitions per task × destination from evidence. For **each** job:

- Both S and V must have loss <0.001, peak valid task-slot MSE <0.005, zero wrong validity flags.
- Each of eight V cells must have ≤4 broken incumbent-correct A/B pairs per 96, no netting fixes, and ≥191/192 requested forms. Report retained, fixed, still wrong, exhaustion and form too.
- Nonfinite values, altered partners, state/deck drift, leakage, unresolved publication, missing arm or failed replay invalidate the comparison. Finite misses stay in the ledger.

**Nominate keep-hold only if it passes all three cases**, with the original 17 passes intact. Otherwise no primary nomination. Report all secondary outcomes and within-source contrasts; even 3/3 for an alternative is a design lead, not a substitute. If only the early fork succeeds, consider changing the original schedule, not a post-failure repair. If none succeeds, stop for design review. This is an enriched validation study, not a rate estimate or MS2 pass. A future confirmation requires a new contract allowing one bounded local extension, fresh seeds, exposure audit and separate authorization.

## Cost, checks and recovery

15 runs, 133,302 new updates, 8,531,328 presentations, 588 S measurements, 33 durable publications and 120 new integration cells. Of these, 7,842 updates are earlier-branch replay. A deployed primary extension would cost one extra original encoder budget **only for flagged cases**; expected update multiplier 1+p at trigger fraction p, excluding checks. The comparison spends more to diagnose the cause. Do not infer p from this sample.

Propose **one T4, 90 minutes all-in**, ≤1.98 units at 1.32/hour, no upgrade or clock reset. Approximate planning range 45–70 minutes from 14F encoder timings and G2 transfer/reload costs; no guarantee. Require CPU synthetic paired-deck, restore, tampering, boundary and reducer tests, a verified noninteractive storage probe, immutable pins and shutdown guard. Before scientific updates require on-device moment/RNG round-trip, strict sampler replay, old-terminal S reproduction (predeclare tolerances before dispatch) and synthetic interrupted equivalence. Demonstrate external new-process restore at the first midpoint. Preserve every verified boundary and record all costs, lost steps and recovery decisions. On uncertainty stop, release and report incomplete, never reroll.

Generate from a recursive checkout with `PYTHONPATH=src:. python -m scripts.e14h_design`. Plan digest `d15e78be940118256fcb3acf0080506dbbf05d4b9429b96b8c1cae9a971b7e83`. Planner and tests cover design arithmetic only; no runner or evidence verifier yet.
