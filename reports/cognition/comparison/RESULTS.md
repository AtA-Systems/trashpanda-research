# Completed three-seed causal-LM comparison

## Conclusion

The modular latent-interface prototype works on this controlled benchmark, but
**these experiments do not establish an advantage over a retrieval-enabled causal
LM, or general interoperability between independently trained models**.

Across all four language directions and seeds, full-test semantic accuracy is
**55.60% modular**, **50.42% causal LM without retrieval**, and **76.69% causal LM
with retrieval**. The retrieved baseline is substantially stronger on these tasks.
The modular model uses fewer estimated dense/attention training FLOPs, but this is
not an equal-FLOPs experiment and does not establish a general efficiency win.

All six baseline trajectories completed before baseline test evaluation. All
**12 baseline reports and 3 modular cost reports** were verified against the Drive
completion manifest and downloaded; no checkpoint binaries were downloaded. The
final worker exited0. GPU release was confirmed: **zero active assignments,
0.00 units/hour**. The comparison is complete; main readiness and follow-up research
remain separate decisions.

## Accuracy and uncertainty

Three seeds, 400 held-out episodes per seed/direction, grouped into 300
world/session clusters per seed. Full-test semantic exact-match percentages:

| Direction | Modular fixed8 | LM without retrieval | LM with retrieval |
|---|---:|---:|---:|
| EN→EN | 55.75 | 51.00 | 77.00 |
| EN→ES | 55.50 | 51.25 | 76.92 |
| ES→EN | 55.42 | 49.33 | 76.33 |
| ES→ES | 55.75 | 50.08 | 76.50 |
| Mean over directions/seeds | **55.60** | **50.42** | **76.69** |

Parameter-budget and wall-budget accuracy tables are identical: validation chose
the same checkpoint for both endpoints in each trajectory, at updates400–800.
These are **not independent replications**. Training still consumed the full
predeclared budgets; costs below are not truncated to the selected update.

Primary EN→EN full-test results, with separate descriptive95% intervals:

| Quantity | Mean | World/session-grouped interval | Between-seed interval |
|---|---:|---:|---:|
| Modular accuracy | 55.75% | [53.19, 58.30]% | [54.00, 57.50]% |
| LM without retrieval accuracy | 51.00% | [48.17, 53.76]% | [45.75, 56.00]% |
| LM with retrieval accuracy | 77.00% | [74.43, 79.55]% | [76.50, 77.50]% |
| Retrieved LM minus modular | +21.25pp | [+18.40, +24.10]pp | [+19.33, +23.50]pp |
| No-retrieval LM minus modular | −4.75pp | [−7.51, −2.12]pp | [−8.25, −1.50]pp |

EN→EN seed-level accuracy, seeds0/1/2: modular54.00/54.00/59.25%; no-retrieval
LM45.75/46.50/60.75%; retrieved LM76.50/77.50/77.00%. The no-retrieval comparison
changes sign on seed2; three seeds do not characterize broad training variability.

Intervals use the canonical `bench.stats.bootstrap`, seed0, 1,000 draws. Paired
model differences preserve episode alignment and resample whole `(seed, world)`
groups. Between-seed intervals separately resample three seed-level statistics;
these are **not a joint hierarchical interval**, are unadjusted for multiple
comparisons, and have limited precision. The all-direction mean above is a point
summary, not a claim of a pooled confidence interval.

In-range (depth≤4) direction/seed means: modular66.56%, no-retrieval LM54.47%,
retrieved LM87.72%. Baseline full-test raw exact match equals semantic accuracy at
the aggregate level. Mean decode-failure rates are1.25% without retrieval and0.083%
with retrieval. Per-seed, language, task and depth results remain in each raw report.
Full-test baseline task accuracies, averaged over directions/seeds:

| Task | Without retrieval | With retrieval |
|---|---:|---:|
| Graph | 42.25% | 46.08% |
| Memory | 49.33% | 99.04% |
| Variables | 60.75% | 62.58% |

These are separately trained retrieval/no-retrieval conditions, not an
inference-only toggle on identical weights. The modular system's previously
reported zero memory-task reads, zero fact-update accuracy and zero episodic gain
remain unchanged. Small replacement-module swap drops alone do not prove robust
interchangeability, particularly at the observed baseline accuracy.

## Matching and compute accounting

The LM has6,312,192 inference parameters versus the modular bilingual active union
of6,363,484 (−0.806%). The union includes the core, both original encoders/decoders
and record-input projection; excludes replacement modules and training-only heads.
The single EN→EN path is4,056,623, not the matching target. Matching inference
parameters does not match objective, gradient exposure, token work or FLOPs.

Same immutable worlds/splits and eligible retrieval records; no gold/expected-read
selection, hidden state or world IDs enter baseline prompts. Corpus shuffling,
next-token training, constant learning rate, validation-only selection, deterministic
kernels and greedy output cap remain frozen. No test-based tuning occurred.

Training dense/attention estimates, **PFLOPs = 10^15 operations**, excluding
validation (reported separately in JSON):

| Seed | Modular, all11 stages | Each LM22k endpoint | Retrieved LM wall endpoint | No-retrieval LM wall endpoint |
|---|---:|---:|---:|---:|
| 0 | 0.33767 | 5.64217 | 11.05352 | 11.20740 |
| 1 | 0.33867 | 5.64217 | 11.28434 | 11.25869 |
| 2 | 0.31875 | 5.64217 | 11.25869 | 11.28434 |

Modular validation is0.023014PFLOPs per seed. Baseline validation varies by
retrieval condition and endpoint and is recorded in every cost record. The modular
estimate includes anchor, language, retrieval/halting and replacement training—not
just the core. Individual stage sampling intervals and inference-world bootstrap
intervals are in `raw/modular-cost-seed-*.json`.

The profiler counts registered dense/attention forward and actual backward matrix
operations, multiply-add=2. It excludes unregistered elementwise, normalization,
softmax/loss/optimizer work, indexing, tokenization, SQLite, I/O and transfers. These
are **qualified FLOPs estimates**, not hardware instruction counts. Historical
modular training was reconstructed from32 sampled original update indices/stage,
freeze paths and final weights—not replayed historical learning or a historical
profiler trace. Inference uses64 sampled complete worlds/seed. Baseline fixed-shape
native updates are256,462,258,176 FLOPs/update.

Original stage clocks used for wall matching are6481.390/6514.643/6507.735seconds.
They include segment work but exclude trainer construction; baseline clocks include
optimizer restoration/checkpointing and validation. Same T4/software tier is not a
claim of the identical physical host, CPU performance or GPU clock state.

| Seed / condition | Eligible wall endpoint updates | Endpoint shortfall | Completed trajectory overshoot |
|---|---:|---:|---:|
| 0 retrieved | 43,100 | 5.072s | 10.243s |
| 0 no retrieval | 43,700 | 8.520s | 7.090s |
| 1 retrieved | 44,000 | 2.782s | 13.104s |
| 1 no retrieval | 43,900 | 14.650s | 0.274s |
| 2 retrieved | 43,900 | 10.736s | 4.164s |
| 2 no retrieval | 44,000 | 3.977s | 11.361s |

The last validation boundary inside each budget supplies the cost endpoint;
training finishes at the first boundary beyond it. Total completed baseline work:
263,200 updates,39,053.772 measured trajectory seconds,1,787.509 Drive-publication
seconds and14.048 selected-export seconds. These shared trajectories supply both
budget reports; **do not add parameter and wall rows as independent training runs**.

Native token exposure is derivable from the frozen schedule:32×(192−1)=6,112
next-token targets/update;134,464,000 at each22k endpoint and1,608,678,400 across all
six completed trajectories. This is schedule-derived, not a recovered independent
hardware counter, and is not equivalent to the modular structured-example/token
counters. Those original per-stage examples, linguistic tokens, iterations, reads,
writes and peak memory remain in the cost ledger and reports. Baseline peak allocated
memory is509,514,752bytes; original modular peak is238,895,104bytes per seed.
Baseline inference is batch32 versus modular batch1; their recorded latency is not
an equal-batching speed claim. Raw cost reports include all four direction FLOPs.

## Execution overhead, provenance and limitations

- Original training executed source `627f801b312e962c3894ddbd172cace11a2dba56`.
  Frozen [plan v2](../comparison-plan-v2.json) SHA-256
  `2f046021bb7d0cb16548536aa1999bafa89ee2b83b68cab125c29187acb30e5c`;
  plan identity `f91492839986dee5a3cfed8c271a02fcb112d5d614e5b67544dae24ace2022d2`.
- Evaluation-only recovery executed
  `f41c4f693963c9da1c1afbafb27983ab080ca980`; its exact-number serialization wrapper
  preserves arithmetic, checkpoints, selection, source hashes and plan identity.
  The one earlier parameter report was retained byte-identically. See
  [recovery notes](evaluation-recovery.md).
- Final evaluation/profiling worker ran17:50:00–18:25:04UTC on2026-12-12
  (2,104seconds including restoration/publication), after setup beginning about
  17:48UTC. Resource release was verified at18:26UTC. Inference profiling alone
  took379.468/431.668/387.661seconds for seeds0/1/2; stage-profiling/setup/transfer
  residuals are not mislabeled as measured training time.
- Earlier authorization attempts, two pilots, inspection and failed evaluation
  recovery are additional overhead. Strict pilot100updates took12.580seconds plus
  0.970seconds validation; its setup/resume work is not included in that number.
  The original overnight observer stopped before collection; its exact runtime
  release time and full exit log were not recovered. No runtime remained by the
  later inspection. **Exact total charged GPU-hours cannot be reconstructed from
  the available logs.** The observed balance delta886.81→869.47units is not an
  itemized billing measurement. Do not present nominal budgets as actual billing.
- Reports/receipts were verified before release. Checkpoint binaries remain on
  Drive. `execution/training-boundaries.json` records all six archive hashes;
  `execution/complete.json` records all15 report hashes. `aggregate/report.json`
  records paths/hashes for all18 evidence inputs.
- Aggregation required one additional JSON-only repair: seed keys in
  `seed_values` are strings (`"0"`, `"1"`, `"2"`) rather than integers. Bootstrap
  draws, statistics and observations are unchanged; a regression test now runs
  the complete aggregate through the strict writer. Aggregation source hashes
  are recorded in the publication manifest.

## Verification

Final CPU regression: **286 passed, 2 hardware skips**,319.65seconds, using:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --no-project --python .venv/bin/python python -m pytest \
  -q -rs --require-feature-deps --strict-markers
```

The skips require CUDA and two visible CUDA devices, respectively. Earlier strict
T4 integration and fresh-process Drive recovery passed; the final actual GPU
comparison/profiling worker exited0. The local complete-evidence aggregation CLI
also exited0, and all18 input hashes plus all frozen measured-source hashes at
`f41c4f6` were independently rechecked. No independent external review is claimed.

## Reproduction and evidence

For GPU reproduction, check out evaluation source
`f41c4f693963c9da1c1afbafb27983ab080ca980` (not the later aggregation-only repair),
restore the pinned environment and Drive, and use the evaluation command in
[`execution/command.json`](execution/command.json) with an authorized future deadline.
Environment settings are in [README.md](README.md). No training is permitted by
the recovery wrapper. The
locally executed aggregate command is:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
uv run --no-project --python .venv/bin/python trashpanda cognition compare \
  --modular reports/cognition/milestone-1/seed-{0,1,2}-report.json \
  --baselines reports/cognition/comparison/raw/seed-*.json \
  --costs reports/cognition/comparison/raw/modular-cost-seed-*.json \
  --output reports/cognition/comparison/aggregate
```

Output must not already exist. Original M1 reports were preserved unchanged.
All per-task/language/depth metrics, paired interventions, original counters,
sampling intervals and historical gates are in the linked machine-readable files.
Historical modular gates remain task=false, swap=false, memory=false,
adaptive=false, causal_use=true. The provisional80% target remains historical,
not a retroactive engineering acceptance rule.

**Interpretation:** useful evidence for a functioning modular prototype, and a
clear negative result for a broad superiority claim against the retrieved LM on
this benchmark. Memory access, frontend alignment and adaptive computation remain
follow-up issues #80–#82. Closing the comparison deliverable does not close epic#69
or make draft PR#79 ready for main.
