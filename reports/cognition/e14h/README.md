# 14H · CPU evidence audit and MS2 recommendation

17 December 2026 · 21:34:16–21:57:41 UTC · CPU only. No new training, GPU, historical test access, threshold changes or edits to frozen evidence. This is a separate diagnostic report, not an experiment decision.

**Formal answer: no.** The original reducer still stops at `Terminal S mismatch`. All 15 terminal screen records differ numerically from the corresponding same-device remeasurement. The [protocol](../../../docs/experiments/cognition-e14h.md) and [runner supplement](../../../docs/experiments/cognition-e14h-runner.md) require exact equality. The original comparison is invalid for formal advancement, with **no nomination**. A later exact reproduction would be additional evidence; it would not make the two original records identical.

**Engineering answer: the discrepancy changed none of the observed certification decisions.** All three primary Keep-Hold extensions cleared the numeric S, V and integration limits. That is evidence for further training on these cases, not proof of a long-tailed distribution, universal convergence or a validated manufacturing policy.

## What was independently checked

- Verified the frozen revision, package and validation digests, G1 eligibility (17 unchanged passes), chronology, 33 checkpoint hashes, receipts, journal metadata, model/optimizer fingerprints, sampler states, optimizer clocks, history bindings, deck replay, fit seal and 15 audit bindings. Repeated the original reducer failure without writing any replacement decision. Examined 588 measurements, 120 integration cells, all five schedules on each source. No new downloads of checkpoints.
- Of 510 valid S task-slot MSE entries, 501 differed, as did 57/60 per-task losses. This is systematic, not a single malformed number. The maximum absolute difference across individual entries was **1.86265 × 10⁻⁹**. Maximum change in the actual gate statistics was **6.05 × 10⁻¹¹** or less for mean loss and **9.32 × 10⁻¹⁰** or less for peak MSE. The closest S decision margins were **0.000516** and **0.004239**, respectively (rounded). Both versions had zero validity errors in every run. No value straddled a threshold. The exact rule remains violated even though the signs of all the decisions are stable.
- CPython 3.13.18, PyTorch 2.16.0+cpu, one thread, math SDPA, deterministic FP32. All 15 restored terminal weights reproduced the same local **decisions** on S and V as the T4. All eight combinations of fit/audit metric code, trainability and no-grad/inference mode gave identical CPU S records per terminal (120/120). CPU and T4 scalars are not asserted bit-identical.
- Reconstructed every integration decision directly from the saved pair and form masks. Separately ran a CPU forward-only replay of **15/15** terminals on the same non-test validation worlds: **120/120** full cell records matched the T4 exactly, including paired, edit, form and exhaustion masks for both incumbent and replacement. Integration decision changes: **0**. The machine-readable supplement lists the replays actually completed. No CPU result was substituted into the T4 ledger.

## Cause: a demonstrated dispatch change, not a proven T4 kernel attribution

`e14h_fit._screen` uses eval mode with no gradient recording but still-trainable parameters. `e14h_fit.load` freezes those parameters; `e14g_audit.evaluate` uses inference mode. PyTorch's [v2.14.1 matrix multiplication implementation](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/LinearAlgebra.cpp#L1922-L1977) explicitly reads the smaller operand's `requires_grad` flag even with gradient recording off. For these non-contiguous inputs the switch can change one flattened matrix multiplication (`mm`) into a batch of smaller ones (`bmm`). The same math need not round identically.

CPU profiling on a late-branching S batch showed this switch in three projections: the pooling query, combined key/value and the output adapter. Toggling just `pool.in_proj_weight` switched two operations; toggling `adapter.weight` switched one. With all 15 saved encoder states, toggling the adapter flag alone reproduced or removed the CPU output differences without changing weights, in either execution mode. On this CPU those differences affected only **unused rows 30 and 31**, so they did not reproduce the T4's valid-row MSE discrepancy. We did not profile the original GPU. The specific kernel responsible for each T4 difference remains unconfirmed.

Two controls strengthen this interpretation. On the same T4 software stack, G2 measured frozen components on both sides and matched 18/18 exactly. Before *any* 14H extension, G2's two frozen starting measurements agreed with one another for each original encoder, but differed slightly from 14H's trainable starting measurement for all three, with identical source and Anchor hashes and training data digest. For 17108 the original 14F certificate measured with trainable weights matches 14H's trainable starting measurement exactly. This argues against training damage or serialization corruption as the explanation. For future studies, evaluate a separate frozen copy through one canonical scoring function on both sides and test exact same-device round-trip before dispatch. No additional compute is recommended for 14H.

## All 15 observations · descriptive only

First S is the first observed certificate crossing, in physical updates relative to the old terminal; negative means before that horizon. All observed crossings were sustained for at least three measurements, with no observed subsequent relapses. A dash means no crossing by the budget, not proof of a permanent trap. S and V local verdicts agreed in every case. Breaks are incumbent-correct pairs lost across eight task/destination cells of 96 worlds each, not independent trials. Thresholds: mean loss <0.001, peak <0.005, zero validity errors, ≤4 breaks and ≥191/192 requested forms per cell.

| Source | Treatment | First S | S peak | V peak | Both local gates | Breaks | Worst cell |
|---|---|---:|---:|---:|:---:|---:|---:|
| 15001 | keep-hold | 4608 | 1.90662e-05 | 1.51628e-05 | yes | 0 | 0 |
| 15001 | keep-cosine | 5632 | 0.000106413 | 0.000130587 | yes | 0 | 0 |
| 15001 | fresh-hold | 4608 | 2.67641e-05 | 2.05665e-05 | yes | 0 | 0 |
| 15001 | fresh-cosine | — | 0.00923917 | 0.0139434 | no | 3 | 2 |
| 15001 | early-hold | 4352 | 4.04171e-05 | 4.56716e-05 | yes | 0 | 0 |
| 15009 | keep-hold | 1024 | 4.64352e-06 | 4.68097e-06 | yes | 2 | 1 |
| 15009 | keep-cosine | 1024 | 1.35554e-05 | 1.33308e-05 | yes | 2 | 1 |
| 15009 | fresh-hold | 768 | 4.73305e-06 | 4.89532e-06 | yes | 2 | 1 |
| 15009 | fresh-cosine | 1024 | 1.29676e-05 | 1.37991e-05 | yes | 2 | 1 |
| 15009 | early-hold | -1024 | 3.23375e-06 | 3.19197e-06 | yes | 2 | 1 |
| 17108 | keep-hold | 4864 | 2.73118e-05 | 2.07465e-05 | yes | 0 | 0 |
| 17108 | keep-cosine | — | 0.0133719 | 0.0177886 | no | 11 | 6 |
| 17108 | fresh-hold | 1792 | 2.48933e-06 | 2.59771e-06 | yes | 0 | 0 |
| 17108 | fresh-cosine | 2304 | 9.71156e-06 | 1.00122e-05 | yes | 0 | 0 |
| 17108 | early-hold | 4182 | 1.42293e-05 | 1.33363e-05 | yes | 0 | 0 |

Keep-Hold preserved 2,302/2,304 incumbent-correct route-world pairs. Its two breaks were on 15009 late branching, one per destination. Across all arms, 13/15 met all numeric limits, 14/15 met integration limits and 118/120 cells met individual limits; all generated 192/192 requested forms per cell with zero exhaustion. 15001 Fresh-Cosine missed local certification but integrated. 17108 Keep-Cosine missed local certification and broke 5 and 6 late pairs. Both non-crossers had mean loss below 0.001: the slot gate mattered. No arm was selected after seeing results.

For the early forks, peak S error at the original horizon was 0.37377 (15001), 0.00012645 (15009) and 0.03716 (17108). Only 15009 had already crossed, at −1,024. Tick 14,000 predates 14F decay but not 14D decay. On 17108 Keep-Hold the two previously problematic categories went from >99.9% of row-17 error to 29% early and 23% late, with the final maximum on row 4, far below threshold. Keep-Cosine retained >99.9% concentration and peaked on row 17. Spanish terminal peaks remained on row 1. Three selected failures are not a reliability cohort; correlated arms are not independent seeds.

## Milestone judgment

**Recommend closing [MS2](https://github.com/AtA-Systems/trashpanda/milestone/2) as the integrated proof of concept only**, by an explicit scope decision rather than treating 14H as a pass. The milestone asks for an integrated English/Spanish system, a trade-off comparison and a minimal single-component replacement check. The [roadmap](https://github.com/AtA-Systems/trashpanda/wiki/Cognition-Roadmap) separates robust repeated refits and double swaps into M3. The decision is defensible even excluding 14H: 13D demonstrated familiar-template integration; [14B–D](https://github.com/AtA-Systems/trashpanda-research/blob/2596f0ba5e091f7cecaa660123e42ed57a67a2b2/reports/cognition/e14pc/README.md) demonstrated successful individual swaps alongside two Spanish failures; 14F observed 40,820/40,960 paired swap successes, but only 9/10 encoder certificates. No claim of uniform replaceability. If all-attempt reliability remains mandatory for closure, leave MS2 open. The audit itself made no status change. See the [subsequent scoped decision](../ms2/).

**Suggested closure note:** “MS2 demonstrates bilingual multi-task generation and successful single-component replacements without partner retraining in the tested setting. It does not establish reliable first-attempt manufacture. 13D failed alternate wording; matched-resource comparisons were inconclusive; 14D and 14F failed their replacement criteria. Extended training was promising on three selected validation cases, but 14H failed exact numerical replay. The CPU audit found no certification decision changes. Prospective reliability remains open.”

## Provenance

14H used a Tesla T4, driver 580.82.07, Torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1 and Python 3.13.18. The three source seeds were 15001, 15009 and 17108, route seeds 114000, 114002 and 117002 and deck seeds 115001, 115009 and 117108. Four terminal extensions per source plus one earlier fork; 8,364 common updates per job, 2,614 additional earlier updates per early fork. Total 133,302 updates, 8,531,328 presentations. Planned new-process external recovery at first midpoint. The clock began 20:26 UTC, seal 21:22:23, last audit 21:25:21, release 21:25:26 before 21:56 cutoff; 0.98 displayed units used by the original study. The CPU audit had no GPU allocation.

Revision `ea844d8bcc558b6aa6ab9f96367afbd1cfd2674d`. Seal `36b85029a9281284052a8f1b8551f1c92a84257bcb182509e210d1bc950b6b00`. Digest of examined audit frames `4fc296edb90ef8f983d9e13da78abf965a04f8e202c330531c250d246584ddf1`.

## Public diagnostic data

[All 15 diagnostic records, gate distances and replay counts](summary.json) · [CPU operator traces](dispatch.json) · [AVX2 spot check](dispatch_AVX2.json) · [MKL COMPATIBLE spot check](dispatch_COMPATIBLE.json) · [Public consistency checks](../../../tests/test_ms2_release.py).

For each terminal, compare the `fit` and `reload` records without rounding before applying the gate. `diff` reports absolute deviations and counts of unequal entries, not a replacement tolerance. `cpu_checks` compares each of eight scoring paths to a CPU reference at fixed weights. The independent forward replay is under `validation_replay`; each `exact` flag compares the full cell, not just the displayed counts. The restricted masks are not published.

The operator trace records matrix shapes, counts of differing tensor values by slot and the number on valid rows. `trainable` and `frozen` refer to parameter flags in evaluation mode. Each CPU dispatch spot check uses only the first terminal. The alternative CPU paths illustrate rounding sensitivity, not a recommended GPU fix. The original study code is pinned above; private checkpoint inspection and time-limited audit tooling are not part of the public package.
