# 14G G1 — Localization passed; G2 eligible

17 December 2026 UTC. One CPU validation pass. No training, GPU or historical test access. The 14D and 14F failures stand.

## Decision

The local screen on the first 32 validation pairs per task identified exactly the two Spanish fact-row-1 cases and one English query-row-17 case. All 17 remaining encoders passed the screen and the separate local and integration checks on the remaining 96 pairs per task. Among those 17, the worst individual cell broke one pair (limit four); all had 192/192 requested-language forms in every cell. The three preassigned healthy stress controls had zero broken branching pairs, so reversal sensitivity is undefined for them, not a challenge failure.

All three challenges cleared the prespecified localization thresholds. Each row below covers 384 branching route-world observations: early and late × EN and ES destinations × 96 paired worlds. The same worlds are shared across destinations. Each recovery and reversal count tracks the original incumbent-correct, replacement-wrong pairs, not a net score change.

| Encoder | Row | Broken | Anchor recovered | Incumbent recovered | Reverse reproduced | Mask / neighbor / opposite recovered | New Anchor errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| 14D-15001 ES | 1 | 138 | 138 | 138 | 135 | 0 / 2 / 1 | 0 |
| 14D-15009 ES | 1 | 165 | 165 | 165 | 162 | 0 / 0 / 2 | 2 |
| 14F-refit-17108 EN | 17 | 29 | 29 | 29 | 28 | 0 / 0 / 0 | 0 |

Total: both value donors separately recovered 332/332 original breaks. Reverse transfer reproduced 325/332 (97.9%). The two newly broken pairs under Anchor repair were both on 15009 late branching, one per destination. Mask-only recovered none. No new Anchor errors on one-hop or lookup.

| Challenge | Early → EN | Early → ES | Late → EN | Late → ES |
|---|---:|---:|---:|---:|
| 15001 | 34 / 33 | 31 / 31 | 36 / 35 | 37 / 36 |
| 15009 | 37 / 36 | 37 / 37 | 46 / 45 | 45 / 44 |
| 17108 | 4 / 4 | 2 / 2 | 11 / 11 | 12 / 11 |

Cells show original broken / same pairs reproduced by reverse transplant. Both value repairs recovered every original break in every cell. The prospective cutoffs were ≥10 broken per challenge, ≥90% Anchor recovery, ≥80% incumbent recovery and reverse reproduction, ≤10% each for mask and neighbor recovery, and ≤4 new Anchor errors per challenge. No thresholds changed.

## Mechanism clues, not optimizer causality

The English defect is highly label-selective. Two of eight second-label categories (l3 and l4) account for 99.955% of row-17 MSE on early branching and 99.968% on late, weighting by occurrence. They represent only 44/192 and 53/192 inputs respectively. Their group MSEs are about 0.14 versus about 0.00001–0.00002 for the other categories. This is not evidence that all second labels were lost. These are aggregate error categories, not a reconstruction of per-example mistakes.

On late branching, changing only the second path label produced mean row-17 A/B distance 9.77 versus 11.48 for the Anchor, with mean direction cosine 0.848. All 96 predicted differences were nonzero. The incumbent reached 11.48 and 0.9999; the healthy English stress control reached 11.09 versus its own Anchor's 11.09, cosine approximately 1. Early branching does not isolate that second label.

For 17108, no pooling head averaged more than 0.00000057 direct attention mass on the second label. The incumbent and healthy control each had a head above 0.98. Contextual token representations can carry label information indirectly. The Spanish cases instead showed high error across all eight fact-label categories, with three heads each putting over 95% mean mass on the relevant fact span. A healthy Spanish control also had one very low-mass head. Head indices need not align across models. The interventions implicate the output payloads; they do not prove a common attention failure, training cause, or that changing one query vector will fix it.

## Next decision

G2 was later approved separately. See [the negative repair result](repair.md). Keep the matched continue-row, reset-row and full-encoder comparison on all three challenges and three forced healthy controls. Require a single row method to qualify across all six. Do not add a label-specific exception or choose a different arm per seed. This is familiar validation data and an enriched sample; the screen's performance is not a population reliability estimate. A later confirmation would still need separate prospective approval.

## Audit trail

Study design 2812204; G1 d1002a0ed0cc851e5b9340f5790ffb446fa7d68d; software f90a4261c8c8f9723967ab5fec7432af5340a151. Linux CPU, CPython 3.13.18, Torch 2.16.0+cpu, one thread, deterministic math SDPA. No newly drawn experimental seeds. All 30 terminal checkpoints verified before inference; 30 targeted tests passed. Completed 19:27:02 UTC before the 19:52:56 cutoff; 1,894.5 seconds from pass claim. A separate offline checker recomputed both screens and same-pair set intersections from all 20 digested records without using the models. No missing records, routing mismatches, failed challenges or other misses. [Localization data](localization.json) contain the aggregate checks, per-cell counts and probes. Results digest: `5dfbc49b24d90edf5403a521e1d14dddcad1f6364ece50698745eb948436a76b`.


[Protocol](../../../docs/experiments/cognition-e14g.md) · [Mechanism question](../../../docs/experiments/cognition-localized-slot-failure.md) · [G2](repair.md).
