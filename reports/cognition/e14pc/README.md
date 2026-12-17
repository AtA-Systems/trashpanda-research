# Experiment 14B–D · Matched resources and single replacements

2026-12-17 UTC · [#101](https://github.com/AtA-Systems/trashpanda/issues/101) · [Frozen protocol](../../../docs/experiments/cognition-e14-confirmation.md) · [14A calibration](../e14a/calibration.md) · [Results](results.json) · [Sealed evidence](evidence.json.gz) · [Resource inventory](inventory.json.gz)

**Decision: neither endpoint establishes competitiveness.** Separately trained S passed the engineering gates at matched compute (C, primary), not matched exposure (P). The predeclared comparison is inconclusive at both. **14D failed** the independent replacement criterion, despite passing incumbent checks. All jobs and scoring completed; these are held-out results, not calibration or validation scores.

## Branching accuracy

Paired means both A and B correct; all-four also requires both relevant and irrelevant edits correct. Percent over five training seeds, two equally weighted branching tasks, four language directions and 256 common worlds per task (10,240 route-world comparisons per arm, not independent trials). Familiar Template 0, English and Spanish, greedy generation with an eight-token limit. Each cell is paired / all-four.

| Recipe | 14C matched compute | 14B matched exposure |
|---|---:|---:|
| S separate | 99.83 / 99.74 | 0.83 / 0.20 |
| J joint | 0.82 / 0.01 | 1.03 / 0.07 |
| J0 end-to-end modular | 0.41 / 0.00 | 0.43 / 0.02 |
| M monolithic | 6.96 / 4.53 | 1.58 / 0.78 |
| M+ supervised monolithic | 71.47 / 64.08 | 45.84 / 35.03 |

| Seed | C S | C M+ | P S | P M+ |
|---|---:|---:|---:|---:|
| 14000 | 100 / 100 | 99.80 / 99.80 | 1.12 / 0.29 | 100 / 100 |
| 14001 | 99.90 / 99.80 | 48.24 / 33.06 | 0.73 / 0.10 | 47.95 / 29.44 |
| 14002 | 99.80 / 99.41 | 46.83 / 35.45 | 0.68 / 0.05 | 19.43 / 8.79 |
| 14003 | 99.71 / 99.71 | 100 / 100 | 0.68 / 0.29 | 44.68 / 30.42 |
| 14004 | 99.76 / 99.76 | 62.50 / 52.10 | 0.93 / 0.24 | 17.14 / 6.49 |

C M+ minus S: −28.36 / −35.65 percentage points (between-seed SD 26.66 / 33.40). P: +45.01 / +34.83 (SD 33.27 / 37.94). Variation is large; M+ reached 100% on one C seed. C S and M+ both scored 100% paired on one-hop and lookup controls. One-hop is largely retention (254/256 exposed bases); lookup has mixed edit exposure. Neither control enters the branching total. Branching form was 100% with no exhaustion in all arms. Weak J/J0 results do not isolate architectural effects from optimization schedule, supervision and available post-prefix updates.

For each endpoint all six simultaneous comparisons are inconclusive: bounded-differences 95% family half-width 148.78 pp before clipping to [−100,100], against 2/3 pp margins. No choice of a narrower interval after seeing results. The 50,000 crossed draws are diagnostic only. See `results.json` under C and P for every interval, engineering failure, threshold, seed omission, discordance, control stratum, cross-language penalty and task/route cell. No inference of superiority, inferiority or equivalence; endpoints are not replications.

## 14D · Where replacement failed

One fresh English and Spanish encoder and decoder per C/S parent; only one role changed per path. All five parents passed the incumbent gates. Structured paired means were 99.30% early, 99.45% late, 100% one-hop and 99.92% lookup. All fresh and incumbent language decoders passed 16/16 ideal calibration. Mean swap form was 100%. No partner retraining or double swaps.

Previously correct pairs broken by replacing the Spanish encoder, **out of all 256 worlds per cell**, not net loss. Each pair of counts is Spanish→English / Spanish→Spanish.

| Parent | Early | Late | Final local encoder validation loss |
|---|---:|---:|---:|
| 14000 | 96 / 94 | 110 / 107 | 0.017089 |
| 14001 | 0 / 0 | 0 / 0 | 0.000208 |
| 14002 | 118 / 119 | 105 / 105 | 0.015685 |
| 14003 | 0 / 0 | 0 / 0 | 0.000237 |
| 14004 | 0 / 1 | 0 / 0 | 0.000167 |
| Mean broken | 16.72% / 16.72% | 16.80% / 16.56% | — |

All four branching means exceeded 2%; two parents exceeded 5% individually, and mean paired drops versus structured exceeded 5 pp. Spanish encoder paired means were 83.05–83.36%. English encoder and either decoder swaps broke at most one pair per cell. No swap broke a paired control success. The two high local losses coincided with the failures, not a validated screening rule. Both output languages were affected; these data do not distinguish a language effect from refit instability. No rerolls. `replacement.systems` includes retained, broken, fixed and still-wrong counts and conditional rates, plus all controls. Failure of the replacement criterion does not change the main decision.

## Learning and cost

![Validation trajectories by endpoint, metric and resource](curves.svg)

P = 5,000 batches (320,000 presentations, not distinct worlds). C cap = 868.953 trillion dense/attention FLOPs per recipe. Standalone costs charge the 2,500-step prefix to each fork, ~563.50 trillion FLOPs before language training. C allows S 16,728 post-prefix updates, J 1,248. M+ has 1,715,504 training-only parameters. Inventory includes per-stage parameter, exposure and target counts.

| Arm | P trillion FLOPs | C updates incl. prefix | C trillion FLOPs | C latency ms batch 1 / 32 |
|---|---:|---:|---:|---:|
| S | 609.15 | 19,228 | 868.93 | 51.83 / 57.74 |
| J | 1,174.41 | 3,748 | 868.46 | 51.79 / 57.18 |
| J0 | 1,200.99 | 3,616 | 868.55 | 48.73 / 55.08 |
| M | 598.18 | 7,260 | 868.56 | 38.68 / 40.91 |
| M+ | 601.46 | 7,220 | 868.51 | 40.86 / 42.63 |

S actually used slightly **more** estimated compute than M+ at equal exposure. At C, the first of three consecutive validations meeting both 95/90 floors cost S 723.3, 627.4, 639.9, 632.0 and 627.4 trillion FLOPs respectively. M+ reached them at 651.4 and 601.5 trillion on seeds 14000 and 14003, earlier than S on both, and did not reach them on the others. Thus the observed advantage is consistency at the cap, **not** demonstrated savings to equal quality. Distinct examples versus repetitions remains [COG-RQ-016](https://github.com/AtA-Systems/trashpanda/discussions/103).

Latencies are means of synchronized per-seed/route batch medians, 3 warmups and 12 calls each, validation inputs. Batch-1 actual/fixed eight-token GFLOPs per answer: C S 1.367/1.444 vs M+ 0.488/0.527. Cached monolith and modular generation have different execution paths; no inference savings claimed. See `scores.main.*.profile` for all samples, percentiles, lengths, throughput, prefill, generation and cache policy. `learning` includes each observed point, first sustained crossing or null, train minus validation loss on different batches, normalized trapezoidal AUC over observed spans and last two-point slopes by axis. Prefix generation unavailable. Elapsed time uses controller begin to last matching validation timestamp, charging forked recipes their prefix duration but not the sibling; includes interruptions within a job. FLOPs use stage-average per-step cost. No interpolation beyond observations.

## Execution and recovery

Research `156418252e124e2a588e7f18a3411137dfc7d906`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Four sequential Tesla T4 assignments, driver 580.82.07, 15,637,086,208 bytes, Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, transformers 5.24.1, FP32 math SDPA. Additional lanes refused; no concurrent training. The shared clock including A ran from Dec 16 00:52:39 to Dec 17 02:31:07 UTC, before the unchanged Dec 17 12:52:39 cutoff. B–D elapsed 14h36m04s from authorization. Hardware verification to release summed ~14h08m24s, not billed time. Release and zero assignments confirmed.

- B/C physical planned work (shared prefix counted once): 112,500 / 192,860 updates, 18.1034 / 18.8976 quadrillion estimated FLOPs. Retained training/validation seconds: B 11,695/1,319; C 13,189/2,632. Peak allocated bytes and stage times per job in `learning`. Optimizer work is included in timed training, not estimated FLOPs. Preprocessing, label creation and optimizer-only seconds were not separately instrumented.
- D gate passed at 00:03:09 UTC; 20 × 8,364 routed updates, 10,705,920 presentations, 2,416 training and 11 validation seconds, 260 saves. See `refits` for per-component provenance. Across B–D 700 publications, 34,048,603,444 payload bytes, ~12,531 logged publication seconds. Elapsed time includes setup, failed transfers, replay and waiting; retained histories do not. Sealed 01:27:08, main scoring complete 02:26:07, swaps complete 02:31:03. No claims repeated.
- SSH 429 between jobs 27/28; job 30 SIGTERM recovery from 500, logged 750 and 1,000 validations matched on replay (at least 500 extra updates, 32,000 presentations; unobserved tail unknown). Storage transport incident at step 5,000. Job 41 disk full during publication: verified identical pending step 1,250 bytes and history before release, resumed from 1,250. Job 48 pipe closed acknowledging already committed step 1,805; verified restore there. No completed fits repeated.

## Offline verification

Recursive research checkout with pinned upstream and project dependencies. No checkpoints, test examples, cloud access or new inference needed. From the repository root:

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_e14*.py
python -m scripts.e14_results
git diff --exit-code -- reports/cognition/e14pc/{results.json,curves.svg}
```

`evidence.json.gz` contains the seal, validation histories, sanitized event timestamps, scored masks, profiles and hash bindings, not raw worlds or credentials. The offline verifier checks the frozen plan, schedules, checkpoint digests against logged publications, claims and score hashes, common panel, counts, refit budgets and decisions. It does not regenerate weights. Pre-publication checks also matched all 80 receipts to their committed journals and all 55 claim files to the seal. Offline suite: 245 passed, 5 warnings. See [14A](../e14a/calibration.md) for separately accounted calibration and pilots.
