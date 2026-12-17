# 14G G2 — No qualifying repair

All 18 attempts completed. **None of the nine treatments of failed encoders passed. All nine forced treatments of healthy controls passed.** Each arm therefore passed 3/6, not the required 6/6. No method nominated. The G1 originals were retained separately: 17/20 passed; all 17 unchanged passes cleared V, including integration. Across both phases there were 304 task/destination cells. This is familiar validation, not new test evidence or MS2 acceptance.

## All terminal outcomes

S and V show mean local losses on the first 32 and remaining 96 validation pairs per task. The last column applies to S certification, V certification and downstream integration separately: all three verdicts agreed in every run. Breaks count incumbent-correct A/B pairs lost per 96 worlds, ordered early→EN / early→ES / late→EN / late→ES. Every one-hop and lookup cell had zero breaks. Every replacement cell had 192/192 requested forms, zero exhaustion. Fixes cannot offset breaks.

| Source | Treatment | Role | S loss | V loss | Branching breaks | S, V, integration |
|---|---|---|---:|---:|---|---|
| 14D-15001 | continue-row | challenge | 0.0170996 | 0.017256 | 33 / 31 / 36 / 37 | fail |
| 14D-15001 | reset-row | challenge | 0.0249394 | 0.0255025 | 38 / 35 / 34 / 34 | fail |
| 14D-15001 | continue-all | challenge | 0.0169992 | 0.0171866 | 34 / 30 / 36 / 36 | fail |
| 14D-15005 | continue-row | control | 0.000207395 | 0.000203033 | 0 / 0 / 0 / 0 | pass |
| 14D-15005 | reset-row | control | 0.00021168 | 0.00020759 | 0 / 0 / 0 / 0 | pass |
| 14D-15005 | continue-all | control | 7.58357e-05 | 7.35387e-05 | 0 / 0 / 0 / 0 | pass |
| 14D-15009 | continue-row | challenge | 0.0160348 | 0.0160764 | 37 / 37 / 46 / 45 | fail |
| 14D-15009 | reset-row | challenge | 0.016036 | 0.0160819 | 37 / 37 / 46 / 45 | fail |
| 14D-15009 | continue-all | challenge | 0.0159951 | 0.0160188 | 35 / 36 / 46 / 45 | fail |
| 14D-15013 | continue-row | control | 0.000239855 | 0.00023485 | 0 / 0 / 0 / 0 | pass |
| 14D-15013 | reset-row | control | 0.000241699 | 0.000237126 | 0 / 0 / 0 / 0 | pass |
| 14D-15013 | continue-all | control | 0.000134901 | 0.000129543 | 0 / 0 / 0 / 0 | pass |
| 14F-refit-17108 | continue-row | challenge | 0.00153819 | 0.00154278 | 4 / 2 / 11 / 12 | fail |
| 14F-refit-17108 | reset-row | challenge | 0.00153932 | 0.00154381 | 4 / 2 / 11 / 12 | fail |
| 14F-refit-17108 | continue-all | challenge | 0.00146902 | 0.00153827 | 3 / 2 / 12 / 12 | fail |
| 14F-refit-17104 | continue-row | control | 4.32343e-05 | 4.32715e-05 | 0 / 0 / 0 / 0 | pass |
| 14F-refit-17104 | reset-row | control | 5.10979e-05 | 5.13928e-05 | 0 / 0 / 0 / 0 | pass |
| 14F-refit-17104 | continue-all | control | 1.93274e-05 | 1.92174e-05 | 0 / 0 / 0 / 0 | pass |

Each local certificate requires mean loss <0.001, every valid task-slot MSE <0.005 and no wrong validity flags. Downstream limits: ≤4 breaks and ≥191/192 requested forms in every cell. One method must pass all six, preferring continue-row then reset-row. Full tuning alone cannot qualify. Every row arm preserved all non-target weights, pre-mask outputs and logits exactly in the specified checks. All partner hashes held. There was no per-case selection.

## What failed

Resetting row 1 for 15001 cut S loss from 0.04755 at update 512 to 0.02494 at 1,024. That was still worse than the original 0.01709; there were 141 breaks versus 138 in G1. Reset on 15009 and 17108 returned near the original error levels. Full tuning on 17108 improved S peak MSE to 0.02989 at 512 but ended at 0.03695. Neither declining mean loss nor an intermediate low constitutes a repair. G1 isolated the defective output; it did not establish that its pooling vector alone could learn the fix. G2 tested short, fresh-optimizer, cosine-decayed repairs, not longer uninterrupted training with preserved moments.

## Reproducibility and cost

17 December 2026 UTC. One Tesla T4, driver 580.82.07, CPython 3.13.18, Torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1. Deterministic FP32 math SDPA. Repair seeds 18000–18005 for the six G2 source groups in table order, paired replay seeds 118000–118005; each reset used its group seed. 1,024 updates per arm, batch 64, 18,432 updates and 1,179,648 presentations. Fresh AdamW, 64-step warmup, cosine to zero; peak 0.003 for row arms and 0.0003 for full. All 36 publications verified; paired deck digests matched at both saves. A deliberate new-process cold restore of the first step-512 save passed after on-device synthetic rollback and deterministic replay. No unplanned recovery. 74 CPU tests and clean archive rehearsal passed.

Start 2026-12-17T19:49:58+00:00, seal 2026-12-17T19:58:46+00:00, complete 2026-12-17T20:01:10+00:00, release 2026-12-17T20:01:13+00:00. Elapsed 675.97 seconds of 3,600 authorized. Displayed balance fell by 0.16 units at 1.32 units/hour; independent idle check confirmed zero assignments and zero billing rate. Offline replay and a separate check of the paired counts, chronology and deck matching agreed.

Revision `2fc0dd519748632f5c25f43c3930a41a0660b833`; software `f90a4261c8c8f9723967ab5fec7432af5340a151`; decision digest `5de969060abb0123b1754e8cd2039c0b007f346c76f507e327e39118a68334db`. See [repair.json](repair.json) for all loss trajectories, local peaks and per-cell counts. No historical panel was accessed.


[Execution supplement](../../../docs/experiments/cognition-e14g-runner.md) · [Follow-up: longer training](../e14h/).
