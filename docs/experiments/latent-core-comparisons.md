# M1 comparative study amendment (#77)

**Status: executed and complete.** See the
[verified comparative results](https://github.com/AtA-Systems/trashpanda/wiki/COG-MS-001-Comparison),
including negative outcomes, separate uncertainty intervals and compute limitations.
This is a follow-on comparison, not a change to the completed M1 runs or their
historical heuristic targets. The frozen design below was not tuned on test results.

## Frozen design

- Reuse the original seeds 0/1/2, exact train/validation/test worlds and immutable
  M1 checkpoints/reports. No new data generation version, test-based tuning,
  pretrained weights, external dataset or hyperparameter sweep.
- Use the existing native Llama constructor, packed token preparation, trainer,
  checkpoint/RNG/sampler recovery and native HF export. The baseline driver is
  budget/selection/publication orchestration, not another optimizer implementation.
- One shared English/Spanish LM supports all four directions. Its target is the
  **bilingual deployable modular union**, not all bundled alternatives or only
  EN→EN: core, both encoders/decoders, and the record-encoder input projection.
  Training-only anchor/state heads and replacements are excluded from inference
  parameter matching, but their training costs remain included.
- Deterministic architecture selection uses parameter counts only: widths
  32..512 by 32, 1..8 layers, four heads, FFN=4×width, tied embeddings. Choose
  minimum absolute count difference, then fewer layers, then smaller width;
  require ±10%. The expected union is 6,363,484 parameters; the selected native
  Llama is six layers, width 256, FFN 1024, context 192, vocabulary 68:
  **6,312,192 parameters (−0.806%)**. The modular EN→EN-only path is 4,056,623;
  do not call this a single-language-path parameter match.
- Independent retrieval and no-retrieval trajectories for each seed. Retrieval
  serializes **all eligible records**, including distractors, using the same
  temporal/session predicate as the modular store. No `expected_reads`, gold
  answer, intermediate state, world ID or hidden task field selects or supplies
  prompt evidence. The prior observation is admissible only in its own session
  at the proper time. This bounded full-corpus text baseline is not a learned
  retrieval ranker or an oracle-positive-record baseline.
- Four direction-marked texts per training episode; vocabulary is from training
  assets plus fixed protocol markers. Shuffle complete documents deterministically
  by corpus seed before packing, so translated answers and observation/query
  pairs are not systematically adjacent training shortcuts. World/episode metadata
  is retained for audit but never tokenized. Native preparation packs unpadded
  next-token sequences and appends EOS, retaining its actual target accounting.
  The objective predicts all text tokens, not an answer-only masked objective.
  Sequence windows can cross example boundaries; held-out generation starts
  from a fresh complete prompt. Train/test worlds are never mixed in packing.
- AdamW, constant LR 3e-4, betas .9/.999, decay .01, clip 1, FP32, batch 32,
  microbatch 8, deterministic kernels. Validation every 100 updates selects
  minimum mean per-example answer-token NLL across all four directions, with
  earliest-update ties. No test evaluation until all six trajectories finish.
- **Parameter comparison:** the best validation checkpoint within 22,000 native
  LM updates. This matches total inference parameters, not FLOPs, token exposure
  or supervision. Native LM tokens must not be equated to structured examples.
- **Wall-clock comparison:** the best validation checkpoint at or before the
  corresponding original seed's measured execution budget: 6481.390080,
  6514.643239 and 6507.735165 seconds. Both endpoints share one fixed training
  trajectory per treatment; no scheduler change at the first endpoint. Safety
  ceiling: 1,000,000 updates. Stop once both endpoint budgets are covered.
  Actual endpoint shortfall/overshoot and selected update are reported, not hidden.

## Hardware and clock qualifications

Request a **Tesla T4**, not a more expensive tier. The new allocation initially
reported the same M1 environment: Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0,
15,637,086,208 bytes VRAM. Match and verify the frozen dependency versions before
training. A separate seed-97 CUDA/Drive pilot must pass before spending on the
six research trajectories; its losses are not used to choose architecture or
hyperparameters. CUDA resume compares four updates against two/save/Drive/
fresh-process/reload/two at rtol=1e-5, atol=1e-6, including optimizer/RNG/sampler.

The [published segment ledger](../../reports/cognition/comparison/m1-cost-ledger.json)
contains all 660 original segment timings and cumulative work counters. Its
execution clock includes training, validation and checkpoint writing, but not
trainer construction, Drive transfers or test evaluation. Baseline timing
includes native optimizer restoration/checkpointing plus validation; selected
exports and Drive publication are measured separately. This setup asymmetry is
explicit: same hardware and an observed execution-time budget are not a claim
of identical work or total allocated GPU-hours. Report allocation/pilot/evaluation
and publication overhead separately wherever observed. A recovered run must
state any lost/unobserved work rather than manufacture an exact total.

An allocation has a 12-hour hard watchdog, with an earlier one-hour setup grace
if authorization/preflight never permits launch. Native updates stop at
optimizer boundaries; archival/Drive verification occurs at the first boundary,
every 1,000 updates and completion. Keep the prior two verified archives, each
containing native continuation state, selected exports and prepared inputs.
Resume with the same absolute ROOT and DRIVE paths on a replacement runtime.
Do not download checkpoint binaries locally. If the cap or authorization blocks
completion, keep #77 open and preserve the latest verified state; never upgrade
hardware or silently enlarge the budget.

## Cost and uncertainty methodology

FLOPs use PyTorch's registered dense/attention dispatch formulas, multiply-add=2,
including actual backward paths. Exclude unregistered elementwise, normalization,
softmax/loss/optimizer operations, tokenization, SQLite, transfers and I/O;
therefore these are **dense/attention estimates**, not total machine instructions.

- Native packed LM updates have fixed shapes. Measure one actual forward/backward
  update and multiply by committed update counts. Measure validation and complete
  held-out greedy decoding separately. Disclose baseline inference batch 32 versus
  the modular evaluator's per-episode batch 1; latency is implementation-dependent.
- Historical modular training is not rerun. Replay its exact sampler stream and
  profile 32 uniformly sampled updates per stage, sample seed 0, on final weights
  with the proper freeze plans. Scale stage means by 2,000 updates and give a
  finite-population sampling interval. Include all 11 stage/module costs and
  validation passes. This estimates shapes/paths; it is not a historical profiler
  trace or a replay of learning. Sampled values and registered operations are saved.
- Profile 64 uniformly selected complete test worlds per seed for every modular
  intervention. Preserve both memory episodes. Scale world-total FLOPs by each
  variant's population world count and give bootstrap intervals. The fixed sample
  was checked for at least two worlds in every required intervention cohort.
  Disable fused evaluation fastpaths only for profiler visibility. Original
  report quality and latency remain authoritative, not instrumented runtime.
- Reuse `bench.stats.bootstrap`: seed 0, 1,000 draws, whole `(seed, world/session)`
  clusters. Report paired baseline-minus-modular differences, modular intervention
  drops, per-task/direction/seed metrics and in-range results. Show world-grouped
  and between-seed intervals **separately**, not as a joint hierarchical interval.
  Three seeds give limited between-seed precision; intervals are descriptive and
  unadjusted for multiple comparisons. Historical gates are evaluated honestly,
  but are not requirements for engineering completion or architectural validity.

## Entry points and delivery

After the plan and source hashes are frozen and published:

```sh
# Run on the verified T4; ROOT and DRIVE are dedicated new comparison paths.
python -m scripts.cognition_baseline_preflight initial --plan PLAN --root PILOT --drive DRIVE_PILOT
python -m scripts.cognition_baseline_preflight resume --plan PLAN --root PILOT --drive DRIVE_PILOT
python -m scripts.cognition_baselines --plan PLAN --plan-sha256 SHA256 --preflight DRIVE_PILOT/preflight.json --root ROOT --drive DRIVE --deadline UNIX_SECONDS

# Offline local aggregation, after all receipts and report hashes verify:
uv run trashpanda cognition compare --modular reports/cognition/milestone-1/seed-*-report.json --baselines BASELINE_REPORTS --costs MODULAR_COST_REPORTS --output COMPARISON_OUTPUT
```

`cognition compare` requires exactly three modular reports, all twelve baseline
seed/budget/retrieval reports, and three modular cost records, with compatible
split identities and plans. It refuses incomplete evidence before creating its
output. The original single-seed `evaluate --protocol research` remains an
honest partial report; the new command integrates the completed comparison.

Current local verification: **273 passed, 2 GPU skips** in the full suite;
**14 focused tests passed**, including existing evaluation tests. These are CPU
checks, not claims of executed GPU baselines or successful Drive authorization.
The test coverage includes leakage/scoping, native bitwise resume, parameter
counting, bounded validation selection, verified archive restoration, paired
aggregation, failed historical gates and non-mutating FLOPs instrumentation.

Publish actual commands, source/config/data/export/report hashes, CUDA preflight,
seed outcomes, uncertainty and cost qualifications before closing #77. Keep
PR #79 draft and epic #69 open for their separate review/completion decisions.

## Pre-training amendment: strict deterministic native kernels

The first seed-97 T4 pilot verified Drive recovery within the declared tolerance,
but exposed that native `seed_everything(deterministic=True)` enabled warning-only
CUDA determinism. That did not enforce the protocol's deterministic-kernel promise.
Before any research trajectories, the shared seeding implementation was made
strict, the redundant cognition-only override removed, and preflight reports and
the launch gate now require `enabled=true, warn_only=false`. This can reject an
unsupported nondeterministic operation instead of silently executing it; callers
already have the explicit nondeterministic runtime option where appropriate.

[Plan v2](../../reports/cognition/comparison-plan-v2.json) records only this
reproducibility/source amendment; treatments, budgets, architecture, data and
selection rules are unchanged. The original plan and first pilot remain preserved.
The complete Drive/native resume and throughput pilot must run again in a separate
`preflight-v2` directory before research launch. No baseline test data was evaluated
and no hyperparameter was chosen from pilot quality.
