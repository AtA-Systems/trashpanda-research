# 14A · Calibration

**[Final calibration report](calibration.md)** · All 30 tuning trials complete; confirmation unresolved. [Ledger](ledger.json.gz) · [Summary](calibration.json)

**[14A-P3 timings and recovery](p3.md)** · Generation and restart gates passed.

[Validation optimization](validation-cpu.md) · [14A calibration contract](../../../docs/experiments/cognition-e14a-run.md) · [Synthetic precision](../../../docs/experiments/e14-precision.md)

**[14A-P2 scaling and validation costs](p2.md)** · Complete. No change to the training recipe approved.

**[14A-P1 T4 measurements and cost scenarios](p1.md)** · Pilot complete; tuning was not authorized at that stage. The sections below retain the offline record.

[Issue #100](https://github.com/AtA-Systems/trashpanda/issues/100) · [Protocol and proposed pilot](../../../docs/experiments/cognition-e14a.md) · [Synthetic traces](cpu.json) · [Strict v2 audit](support.json) · [Revised v2.1 audit](support-v2.1.json)

## v2.1 · Offline support passes; pilot requires separate approval

The approved amendment changes only the lookup **edit** exclusion for pre-13D training-only facts. All 16 cells filled at their original sizes. The dry run reproduced 89,728 distinct canonical fact sets across the four splits. No test predictions, fitting or GPU allocation. No split frozen. The historical ledger hashes, seeds and held-out one-hop and branching cell hashes match v2 exactly. The larger lookup reservation changes both lookup training pools and, via the shared sequential training RNG, the subsequent ES draws. No existing study weights or frozen training streams are involved.

| Lookup pool | Bases | Historically trained bases | Neither edit trained | Relevant only | Irrelevant only | Both |
|---|---:|---:|---:|---:|---:|---:|
| Candidate test | 256 | 0 | 1 | 35 | 13 | 207 |
| Validation | 128 | 0 | 1 | 9 | 7 | 111 |

**382 of 384** quartets include at least one historically trained edit. The paired lookup outcome still concerns unseen bases. All-four lookup is a mixed-exposure control, not evidence about entirely unseen edits. Report the four exposure strata descriptively without changing the denominator or selecting on exposure. One fully unseen quartet per split cannot support a separate conclusion. None of the inputs overlap historical scored, calibration, validation or 13D pools. No current training facts overlap held-out facts or edits.

## Original v2 decision: stop for lookup design review

The v2 proposal cannot reserve the 256 test and 128 validation lookup worlds under the inherited 13D edit rule. **At most 106 disjoint quartets exist**, even with optimal selection. Changing the RNG or increasing the sampling patience cannot supply even the test panel alone. This is a data constraint, not a comparison of model quality. No manifest was frozen or scored.

Of 18,816 canonical assignments (choose three keys from eight, then assign three distinct values from eight), 13,159 survive scored/validation and 13D exclusions. Only 1,888 also avoid historical training. A and B share one assignment. The relevant edit swaps their values; the irrelevant edit replaces B’s value with an unused one. Each quartet therefore needs **three compatible, distinct facts**, not just any three facts.

For each key set, enumerate every surviving assignment, all six ordered question pairs and all unused replacement values. After removing duplicate unordered triples only 244 candidates remain. Even ignoring conflicts that is fewer than 384. For the exact maximum, branch on a contested fact: either take none of its triples, or take one and remove every overlapping triple. Key sets cannot conflict, so sum their maxima. The deterministic sampler accepted 32 of 256 test and 23 of 128 validation lookup quartets in 100,000 proposals per cell. All other cells filled, including the training pools counted after the shortfall. The sampler is a separate check, not the proof. All partial draws are diagnostic only.

One-hop retains 4,014 available facts but only 38 not exposed to historical training. It remains a retention control. Do not transfer its exception to lookup without review. Possible revision: protect unseen lookup bases while allowing pre-13D training-only overlap for edits, stratify by exposure, and explicitly narrow the all-four novelty claim. Alternatively change the lookup generator and recheck comparability. Neither change was applied in the original v2 audit. The first was subsequently approved for the offline v2.1 revision above.

## What equal estimated compute would buy

A local S update does not run the core. It is much cheaper than a J update even after accounting for alignment targets. The **whole recipe** still pays for the shared 10,000-step prefix. Do not read these counts as timings, convergence or evidence of a quality advantage.

| Graph | Trainable parameters | Deployed bilingual union | Dense/attention FLOPs per batch | Candidate C steps incl. prefix |
|---|---:|---:|---:|---:|
| Structured prefix | 2,907,730 | — | 56,349,917,184 | 10,000 |
| S continuation | 4,633,716 | 6,337,142 | 4,564,705,280 | 76,916 |
| J continuation | 6,337,142 | 6,337,142 | 61,090,791,424 | 15,000 |
| J0 | 6,336,628 | 6,336,628 | 60,049,301,504 | 14,468 |
| M | 6,328,512 | 6,328,512 | 29,908,942,848 | 29,052 |
| M+ | 8,044,016 | 6,328,512 | 30,073,061,376 | 28,892 |

The largest inventory gap is 0.1362% relative to S. M+ removes 1,715,504 auxiliary parameters at deployment. M/M+ use a tied 73-token vocabulary, longest prompt 34, generation bound 42 including the prompt, padded context 48. Modular text inputs use 32 tokens including BOS/EOS and padding. S/J use detached Anchor targets; J also makes a second decoder pass through predicted slots. J0 has no Anchor or learned validity classifier. The prefix uses the same losses and trained components as 13B2, sharing the target projection once across losses and omitting the historical shift. Synthetic stage fixtures are independent, not an actual trained fork.

All four directions agree per graph. The CPU candidate cap is 868,953,128,960,000 FLOPs; rounding down to full four-batch blocks loses at most 0.0184%. If validated on the target device, a six-trial tuning ceiling would be 5,213,718,773,760,000 per arm. Computing one prefix per tuning seed across three configurations would cost about 20.43 PFLOP physically for all tuning fits. At five blocks, P and C would require 450,000 and 771,640 physical updates respectively (37.01 PFLOP combined, one shared S/J prefix within each endpoint, no cross-endpoint reuse). This excludes validation, pilot, replacement, transfer, recovery and scoring. Not a GPU-hour forecast or an approved budget.

## Reproduction

From the recursive research checkout with the [test dependencies](../../../README.md), on CPU:

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q tests/test_e14*.py
python -m scripts.e14_profile
python -m scripts.e14_data  # v2.1: exit 0, support-v2.1.json
python -m scripts.e14_data --strict-lookup  # v2: expected exit 1, support.json
```

Intel Core i9-10900KF as reported by the host, Python 3.12.3, torch 2.15.0+cu132, transformers 5.27.0, CPU only. Local versions differ from the upstream Python 3.11 CI constraints. Compare `blocks` and `endpoints` across environments; replay hashes and checkpoint byte counts are environment-specific. Each graph used four synthetic traced updates and one next update executed twice across in-memory restore. No held-out predictions, pilot, sweep or confirmatory fit. No allocation or recovery budget consumed.
