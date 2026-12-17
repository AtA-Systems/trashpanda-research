# 14G — Can we repair one encoder slot without retraining its partners?

**Design v1 · 2026-12-17 UTC · proposal only.** [Offline ledger](../../scripts/e14g_design.py) · [Research thread](cognition-localized-slot-failure.md) · [14E](cognition-e14e.md) · [14F](cognition-e14f.md). Not a runner, execution freeze, compute grant, or MS2 acceptance test. No changes to the failed 14D or 14F verdicts.

## Decision to make

Can an encoder manufacturer use only a frozen Anchor, its own training examples and a local screen to identify and correct one defective output row? Seek **one fixed rule** for all three known failures. Stop at the first *study* that supports such a rule; do not iterate until individual encoders pass. Leave the general theory for the separate research thread.

14D had two Spanish failures; 14E established a causal payload defect in fact slot 1 on validation. 14F had one English failure (`14F-refit-17108` on 17002) despite the stable schedule. Its validation errors concentrated in slot 17, and it broke 19/18 early and 22/22 late held-out pairs across the two destinations. That is evidence of association, **not** proof that slot 17 caused the failures. The 14F local screen rejected it before scoring; it would be misleading to remove it and call 14F a pass.

### Why a row repair is plausible

`role_core.layout` duplicates the valid rows into two banks. Fact row 1 describes the second listed fact. Query row 17 encodes the repeated start/target and the second path label on two-hop graphs; its label field is padded on one-hop and lookup, but the row itself is valid. Both suspect rows are at within-bank offset 1. Do not equate output position with an internal neuron or assume a shared cause.

`TextEncoder` has 32 learned pooling queries, each 256 numbers. The queries independently read the same contextual token states; output projection, normalization and validity head are row-wise. Changing one query should leave the other 31 outputs unchanged. It **cannot** create features missing from the shared representation. This makes a 256-parameter repair both a practical patch and a test of whether existing features suffice. No second encoder, inference-time solver, extra decoder, or downstream gradient.

## Inputs and firewall

- Pin research `e3e6b75d011c639c95200a5d6ab6b49419c9c151` and software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Use original terminal artifacts only: five 14C/S and five 14F/S parents, each with its original EN and ES encoder refits (20). Verify old identity/receipt chains using their original serializers, then independently hash loaded modules via `training.weight_hash`. Check each parent, Anchor, tokenizer, role, seed, clock and validation provenance. No decoders except the parents' incumbents for detached evaluation. No historical test rows, ordered panel bytes, membership lists, test generators, scores or answer masks in workers. Restore only specifically identified states after separate authorization.
- Use the previously verified non-test bundle `e14_lock.POOLS`, template 0. Only the matching source training split supplies optimizer examples. Validation rows 0–31 per task, A/B only, supply **screen S** (256 questions). Rows 32–127, A/B only, supply **audit V** (768 questions); also retain genuine edit diagnostics for early/late/lookup on V, non-gating. No fictitious one-hop edits. These are familiar validation examples, not a fresh holdout. S and V are disjoint within this study but prior validation use and deliberate enrichment preclude a frequency estimate.
- Before any fit, lock the ledger, environment, exact checkpoints, all thresholds and scripts. Keep V inaccessible to the optimizer. Seal every repair candidate and local S result before evaluating any repaired candidate on V. No downstream result, incumbent representation, failure label or checkpoint choice may enter the repair. Record all attempts, including rejected ones. No test access under any outcome.

## G1 · Bounded causal check, CPU first

Recompute local errors, validity logits and unmodified integration for all 20 originals. Blind the screening function to seed, language history and downstream outcomes. Use the unchanged 14E local gate: mean of four task losses <0.001, maximum valid task-slot MSE <0.005, zero wrong validity logits at threshold zero. For each slot take the maximum MSE over tasks where valid. Keep passes untouched. For a miss with no wrong validity and **exactly one** slot at or above 0.005, target that row. All other misses are unsupported, not a reason to pick the worst row anyway. No Anchor `field_head` classifier.

| Challenge | Hypothesized row | Preassigned successful stress control |
|---|---:|---|
| `14D-15001` ES | 1 | `14D-15005` ES |
| `14D-15009` ES | 1 | `14D-15013` ES |
| `14F-refit-17108` EN | 17 | `14F-refit-17104` EN |

Controls match language and source study, not parent. Use each component's own partners. The remaining originals are unmodified controls. Require the screen to route exactly the three cases to their hypothesized rows and keep the other 17. A mismatch stops advancement; report it rather than altering the rule.

On V, for each challenge and its stress control, freeze everything. Measure incumbent and refit, then splice only the nominated row **before** masking, following `e14e_diagnostic._splice`: Anchor values into refit, incumbent values into refit, refit values into incumbent, Anchor mask only, neighboring Anchor values (0 or 16), and same-offset opposite-bank Anchor values (17 or 1). Keep all other values and validity decisions unchanged. Use the real greedy language paths and original eight-token ceiling. Score EN and ES destinations separately. These are diagnostic operations, never a deployable repair. Do not use 14E's hard-coded `_uses` edge attribution for query slots.

For each case, pool only early/late × both destinations for the localization check (384 route-world pairs); report all four constituent cells. With paired success masks I and R, define B = I AND NOT R. Count **the same B bits** recovered by each repair and lost under reverse transfer, not net score movement. With fewer than ten broken pairs mark low signal. Otherwise require Anchor payload recovery ≥90%, incumbent payload recovery ≥80%, reverse transfer reproducing ≥80%, mask and neighbor each recovering ≤10%, and at most four newly broken previously refit-correct pairs under Anchor repair. Opposite-bank intervention is descriptive. These are prospective diagnostic screens, not significance tests. Log collateral changes on all tasks, including gains. Do not transfer a validation conclusion to the old test panels.

**Quick mechanism probe, not a research detour:** inspect pool inputs without changing the production forward. Recompute per-head attention for rows 0/1/2 and 16/17/18; measure mass on the corresponding fact span or query label, entropy and label-conditioned value error. On late A/B the second label changes with first label and facts fixed: compare predicted row-17 A–B distances with Anchor distances and direction cosine. Early A/B share that second label; do not treat them as an isolated second-label contrast. Report zeros, missing denominators and all controls. Attention is descriptive. Time-box G1 to 60 CPU minutes after verified restoration, one pass; stop incomplete on missing evidence. No mechanistic interpretation is required beyond the intervention gate.

**Stop before GPU** for a screen mismatch, low signal, incomplete evidence, or a challenge that fails localization. Do not tune thresholds or move V boundaries. If all three localize, G2 is eligible subject to separate implementation checks and budget approval.

## G2 · Equal-example repair comparison

Start each arm from the **same original terminal**, not a previous repair. Run all arms on three challenges and three forced healthy stress controls (the latter only to test damage at the indicated row; they are not deployed). No seed search, best-of selection or quality-based extension.

| Arm | Changed parameters | Purpose |
|---|---|---|
| `continue-row` | just the screened 256-vector | Can more targeted learning suffice? |
| `reset-row` | same vector, freshly initialized once | Does resetting its initial state help under the identical optimizer? |
| `continue-all` | entire original encoder | Practical comparison with ordinary local fine-tuning; not an automatic fallback |

For a row arm optimize a detached standalone vector, differentiably substitute it for the selected row in the full 32-query forward, and copy it back once. Never run AdamW over the matrix with zeroed gradients: decay and moments could change untouched rows. Reset draws one CPU FP32 vector `torch.randn(256, generator=torch.Generator().manual_seed(seed)) * .02`. All other parameters and buffers frozen. Minimize valid-example mean squared feature error on the selected row plus BCE for its validity logit on all rows of the batch. For `continue-all` use the unchanged full 14E baseline local objective. No validity-mask oracle in inference. `continue-all` differs in loss, rate and scope: success cannot by itself prove a shared-feature defect.

- Cases in table order, challenge then control, seeds 18000–18005. Reset uses the named seed. All arms per input share a fresh `e14_stream.Stream` deck seeded `100000+seed`, size 64. For each update traverse one/early/late/variables, draw eight distinct pairs via `_draw((language, task))` from that source, retain A then B. No half-rate route clock. Log and compare batch-ID digests across arms. Reuse is intentional; count presentations, not unique worlds.
- Fresh AdamW (.9,.999), eps 1e-8, decay .01, `foreach=False`, clip norm 1, deterministic FP32 math SDPA. 1,024 physical updates each. Peak .003 row arms, .0003 full; step n=1…64 linear to peak, then peak × (1+cos(π(n−64)/960))/2. Log S at 0 (after reset if applicable), 64, 256, 512 and 1,024. Save at 512 and 1,024. Terminal alone counts. Verify untouched state, non-target pre-mask outputs and logits exactly on identical S/V batches for row arms; unexpected drift invalidates the comparison. Hash all partners before/after. Require synthetic rollback, deterministic restore and real-device isolation tests before the study.
- Total 18 short runs, 18,432 updates, 1,179,648 row presentations (393,216 before counting arms), 36 durable saves. Proposed one T4, 60 minutes maximum including transfers, setup, recovery and verified release, **not authorized**. At the previous 1.32 units/h rate that caps exposure at 1.32 units if unchanged. Check feasibility before approval; no budget carryover. Prior 14F full encoder jobs took about three minutes for 8,364 updates including three saves. The shorter runs still pay setup, evaluation and storage overhead. This is a planning allowance, not a benchmark.

## Decision and stopping rule

Independently recheck terminal certificates on S and, separately, with identical loss definitions over all 96 V pairs per task (do not silently slice back to 32). For each original and repaired component, compute `popcount(I & ~R)` for each task and destination on V. **At most 4/96** broken per cell (integer ≤5%), exact requested form ≥191/192 per cell, no netting fixes. Log masks, fixed/retained/broken/still-wrong, exhaustion, all slot errors and update cost. This is a validation screen, not a replacement for the five-parent 14F gates.

1. Any invalid input, corruption, leakage, missing arm, drift or nonfinite result → invalid/incomplete. A finite miss stays in the ledger. Report 20 original and 18 repaired attempts separately (304 A/B integration cells). Report whether each of the 17 unchanged passes also clears V local and downstream limits. A miss there blocks advancing the screen even if all repairs work.
2. One arm must meet both local gates and every downstream limit on **all three failures and all three forced controls**. Prefer `continue-row` if both row arms qualify; otherwise `reset-row` if it qualifies. No per-seed menu. If only full tuning works or neither row arm qualifies, report no narrow patch and stop for design review. Never change the historical scores.
3. A qualifying row arm is a **candidate**, not an MS2 pass. A later prospective study must approve a bounded two-stage manufacturing contract explicitly: one deterministic local correction at most, no partner feedback, no discarded starts, all initial and final results and cost reported. This differs from 14F's first-attempt criterion. If first-pass manufacture remains mandatory, pursue prevention instead. Require new seeds and a new feasibility/exclusion audit including 14F before any new confirmation. No assumption that another eligible panel exists.

Reproduce the proposal in a recursive checkout: `PYTHONPATH=src:. python -m scripts.e14g_design`. Digest of the `plan` object: `c3a73d4d266ee0086d69eac2034931a3426833cb016441f8d0dc5e75b91a732c`. The helpers test arithmetic only; the eventual verifier must independently reconstruct the screen, masks, invariants and all run flags from evidence.
