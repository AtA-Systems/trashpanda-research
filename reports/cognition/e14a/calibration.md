# Experiment 14A · Calibration complete, comparison unresolved

2026-12-16 UTC · [#100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Design v2.1](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-014) · [Frozen 14A contract](https://github.com/AtA-Systems/trashpanda-research/blob/a9ecb6433b4872874d6a3a9eb6fb43d312fa7c13/docs/experiments/cognition-e14a-run.md) · [Ledger](ledger.json.gz) · [Computed summary and candidate schedules](calibration.json)

**Batch 64 passed the screen. All 30 tuning trials finished.** S and M+ had high selected branching validation scores, but their relative performance reversed across the two tuning seeds. Neither the precision analysis nor remaining time supports a confirmatory claim. No 14B/C fit, 14D refit or test scoring. Do not use calibration weights as confirmation.

## What ran

Research `a9ecb6433b4872874d6a3a9eb6fb43d312fa7c13`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Two sequential Tesla T4 assignments (15,637,086,208 bytes each, driver 580.82.07), Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1, deterministic FP32 math attention. Fresh fits, training and validation only, [v2.1 support](support-v2.1.json). The one-hop retention and mixed-exposure lookup controls are outside the branching totals. No historical model reuse. See [P1](p1.md), [P2](p2.md) and [P3](p3.md) for separate pilots, timing, parity and external restore. P1/P2 were earlier separate windows; P3 is included below.

For each arm the two numbers are **paired / all-four** correct, summed over early/late, four directions and 128 validation worlds per task. Denominators count repeated directions, not independent observations. The screen used seed 14400, grid 0; fitted generation parity was required at the first validation of every text fit in the screen. Grid columns sum terminal results over seeds 14300 and 14301, not best snapshots.

| Arm | Screen 16 /1024 | Screen 64 /1024 | Grid 0 /2048 | Grid 1 /2048 | Grid 2 /2048 | Selected |
|---|---:|---:|---:|---:|---:|---:|
| S |1024/1024|1024/1024|2026/2022|42/14|2023/2020|0|
| J |24/4|16/0|11/0|20/0|5/0|1|
| J0 |0/0|0/0|0/0|5/0|0/0|1|
| M |2/0|3/0|12/1|71/29|8/2|1|
| M+ |670/557|840/752|1933/1884|573/371|103/40|0|

Largest losses were J's 8/1024 paired and 4/1024 all-four, within 3 and 5 percentage points respectively. This relative screen does not certify absolute quality. The frozen gate estimated 7.374 hours for tuning versus 19.513 available. Actual gate to sweep completion was 6.31 hours including interruption. Grid `(peak LR, warmup fraction, decay)`: 0 `(0.0003,.05,.01)`, 1 `(0.0001,0,0)`, 2 `(0.001,.05,.01)`. Shared 2,500-step prefix fixed at 0. Select by paired total, then all-four, then earliest grid index.

All selected terminal generations had canonical form with no exhaustion. M got all lookup pairs yet only 71/2048 branching pairs. Weak J, J0 and M scores therefore cannot be explained simply by output formatting. C affords J only 1,248 post-fork updates versus 16,728 for S. Optimization opportunity, schedule sensitivity and differences in supervision remain alternative explanations, not grounds for extra tuning or dropping an arm.

## Ledger and interruption

The original shared clock started 00:52:39 UTC. Final release at 11:37:22 UTC: **10h 44m 43s elapsed**, 13h 15m 17s left until 2026-12-17 00:52:39 UTC. Both releases reported zero assignments. The 12 screen and 32 sweep jobs include four physical prefixes. Screen: 192,900 updates, 813 checks. Sweep: 221,432 updates, 1,020 checks. Successful publications including the drill: 359, 26,670,343,533 payload bytes, 7,033 seconds. Training/validation seconds in `calibration.json` are worker measurements on retained histories, not total machine time. Elapsed time includes failed transfers, restart, setup, P3, and shutdown. Dense/attention estimates exclude optimizer and evaluation. Logical totals charge every recipe for its prefix.

Trial 20 (M+, config 1, seed 14301) lost an uncommitted tail when controller-side Drive refresh hit a 120-second transport timeout before publishing step 5,415. First T4 released at 09:30:56. Verified absence, clean prior receipt and noninteractive storage probe before allocating at 09:31:43. Identical source, hardware class and environment; restored external step 4,000. All six logged validation loss/paired/all-four triples through 5,415 matched exactly on replay. No comparison of uncommitted weights was possible. Count 1,415 extra updates (90,560 presentations) physically, not as new evidence. No earlier trial repeated. This was a controller transport failure, not spontaneous VM reclamation.

## Precision: descriptive, not independent replication

M+ minus S was −102 then +9 paired and −145 then +7 all-four successes out of 1,024. Mean differences were −4.54 and −6.74 pp, with between-seed sample SD **7.66 and 10.50 pp**. Two selected seeds give one degree of freedom. The conditional world SEs, 1.06 and 1.22 pp, do not account for that instability. J−S and M−S variation and all six ordered contrasts appear in the summary. No ranking or non-inferiority conclusion.

For 256 worlds/task, use the larger of 4 pp or observed SD per contrast; scale world SE by √(128/256). Prospective six-contrast Bonferroni t half-widths for M+ are 17.02/23.15 pp at 5 blocks, 8.54/11.54 at 10 and 5.51/7.36 at 20, all wider than the 2/3 pp margins. Sensitivity only: 50,000 Gaussian draws per block-count and correlation (0 or .9), seed 14915, true parity, fixed projected widths. Zero of 50,000 passed all six at five blocks in either scenario. These aggregate draws are not a coverage test, model of rare failures or simulation of the engineering floors. See [crossed synthetic coverage failures](../../../docs/experiments/e14-precision.md). The bounded fallback under independent blocks and independent within-task worlds gives 148.78 pp at five blocks; do not substitute degenerate bootstrap intervals. No useful adjusted interval method or block count is frozen. Review the risk of inconclusive results before fitting.

## Resource decision

Use screened batch 64; P targets 320,000 rows per arm (5,000 steps), C caps each recipe at 868,953,128,960,000 FLOPs. C endpoints including prefix: S 19,228; J 3,748; J0 3,616; M 7,260; M+ 7,220. Full integer costs and draft schedules for seeds 14000–14004 are in `candidate_only`. P and C are paired but independently scheduled. D is separate: four fresh refits per C/S parent, 8,364 routed updates each. No D time included.

Using [preflight accounting](../../../docs/experiments/cognition-e14-confirmation-preflight.md), sweep mean per-stage step and validation seconds, 19.09 s mean per publication, 440 saves and 60 s/job gives 5.14 h P + 6.13 h C before non-fit work and reserves. Even at release only about 31 minutes of unpadded non-fit allowance remained after the 12% time margin and 180 s shutdown reserve. **Planning assumption, not a measurement:** allow 60 s per terminal for external restore, scorer initialization, twice-validation-size generation and inference profiling (50 models), plus 600 s for shared setup and lock checks. With this allowance, total P+C is 13.78/27.33/54.43 h for 5/10/20 blocks. The minimum exceeds time available even before D. The time conclusion depends on that allowance; the unresolved precision and execution locks are independent blockers. No partial endpoint, fewer seeds or deadline extension.

## Reproduce offline

From a clean research checkout with Python 3.12, NumPy 2.5.5 and pytest:

```sh
python -m scripts.e14_ledger
python -m scripts.e14_calibration_report > /tmp/calibration.json
cmp /tmp/calibration.json reports/cognition/e14a/calibration.json
python -m pytest -q tests/test_e14_{calibration_report,sensitivity,variation,precision,confirmation,replacement_plan}.py
```

The public ledger retains masks, trial identities, event timings and checkpoint hashes, not weights, private storage identifiers or credentials. The verifier checks the exported record and recomputes the gate, histories, replay and selection; it cannot independently authenticate external files. Use [the next-stage checklist](../../../docs/experiments/cognition-e14-confirmation-preflight.md) before further work.
