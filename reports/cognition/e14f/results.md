# 14F — Prospective single replacement · FAIL

**17 December 2026 UTC.** Evidence complete. This all-attempt failure stands independently of the [subsequent milestone decision](../ms2/). The frozen v2 all-attempt rule required successful manufacture and integration. One first-attempt English encoder failed certification and four individual integration cells. No reroll, exclusion or retrospective threshold change.

## Evidence and decision

All five bilingual parents met the aggregate prerequisites. Structured→original paired accuracy was 5,108/5,120 (99.77%), incumbent 20,448/20,480 (99.84%), single swaps 40,820/40,960 (99.66%). These descriptive totals are correlated route-world observations, not independent trials. Across swaps: 40,809 retained, 87 broken, 11 fixed, 53 still wrong. Fixes never offset breaks. All 32 pooled cells met the mean break limit (worst 22/1,280; limit 25). Form was exact on every incumbent and swap output; all 20 language decoders calibrated 16/16.

**14F-refit-17108**, English input, parent 17002, failed the prospective validation certificate before panel access. Mean loss 0.00153648 (required <0.001), peak task-slot MSE 0.03989897 (required <0.005), zero incorrect validity flags. Nine of ten encoders certified; all nine stayed within individual limits, including all five Spanish refits. The rejected encoder was integrated as required. All four individual misses out of 160 cells came from it:

| Branching task | EN→EN broken / 256 | EN→ES broken / 256 | Maximum allowed per cell |
|---|---:|---:|---:|
| Early | 19 | 18 | 12 |
| Late | 22 | 22 | 12 |

This refit accounts for 81 of 87 broken route-world pairs. Every other refit broke at most one per cell. The certificate identified the only outlier; that does not justify substituting a certified-only verdict or inferring population reliability from five parents.

**Diagnostic lead, not a causal finding:** on the familiar validation A/B slice, zero-based input slot **17** accounted for 98.86% of early and 98.62% of late branching valid-slot MSE (slot means weighted by valid counts). This is the second query-bank slot, not the second fact-bank slot (1) implicated in 14E. Slot 1 MSE was about 0.000057 on each branching task. The next informative test is a separate validation-only slot-17 repair and reverse transplant with controls. No such intervention was performed here. The stable recipe did not eliminate rare failures; 14F does not compare schedules or establish the optimization mechanism.

## Execution and verification

Single Tesla T4, driver 580.82.07, CPython 3.13.18, Torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1. Parent seeds 17000–17004, refits 17100–17119, panel seed 17200. Start 15:32:38; fit seal 17:56:14; evidence complete 18:00:52; release confirmed 18:00:56. Total 2h28m18s of 5h, balance decrease 3.22 units, zero active assignments and 0.00/hr verified. One planned external step-250 restore in a fresh process; no unplanned recovery or repeated score.

30 terminal fits, 263,420 updates, 16,858,880 row presentations, 245 checks, 110 verified checkpoint publications. The seal preceded panel delivery. All ten exclusive claims resolved once, covering 376,320 question-path outcomes. The controller verifier and a separate frozen CLI replay with trusted manifest and evidence pins returned identical decisions. The local operations audit checked the ordered jobs, journals, claims, timings and release. No test examples were read during verification. One-hop measures retention; both branching tasks avoided old training, while 254/256 lookup quartets had at least one historically exposed edit.

Research e3e6b75d011c639c95200a5d6ab6b49419c9c151; upstream f90a4261c8c8f9723967ab5fec7432af5340a151.

[Protocol](../../../docs/experiments/cognition-e14f.md) · [Reservation and exposure](README.md) · [All-attempt cell counts](results.json) · [14G localization](../e14g/). No individual masks or restricted inputs are included.
