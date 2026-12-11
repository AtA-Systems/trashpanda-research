# Research Milestone 1 — functioning modular prototype and initial evidence

[Milestone board](https://github.com/AtA-Systems/trashpanda/milestone/1) ·
[draft PR #79](https://github.com/AtA-Systems/trashpanda/pull/79) ·
[engineering audit](../../../docs/implementation/cognition-milestone-1-audit.md).

**Milestone evidence is available; child-issue audit and further research continue.**
This study established a usable research platform, not a mature-system launch.
Its engineering and initial learned behavior justify focused follow-up work;
architectural superiority, reliable learned memory use, and unrestricted
reasoning remain unproven. The integration PR is not ready for `main`.

## Historical targets are reference points, not the milestone definition

The original 80% target was an arbitrary LLM-proposed heuristic, not calibrated
against a measured baseline. Other numerical targets were also provisional
research reference points. Preserve their definitions and actual results for
transparency, but do not treat an unmet target as architectural disproof or as
a reason to keep unrelated, verified engineering issues open. No original
report values, gate fields, or thresholds were rewritten for this milestone.
Future comparisons and any new targets require justified, frozen experiment
plans rather than tuning on the observed M1 test set.

## Execution and immutable evidence

- Seeds **0, 1, 2** each completed **22,000 updates** across 11 stages; **66,000**
  total. One Tesla T4, FP32, CPU memory/index operations, no pretrained weights.
- Original seed/split identities: `reports/cognition/research-plan.json`.
  GPU amendment: `reports/cognition/colab-plan.json` and
  `docs/experiments/latent-core-colab.md`. Model source:
  `aae62d8177e7802cb9c67257e9db8e2dc1e18bcd`.
- [summary.json](summary.json) binds report hashes, final checkpoint identities,
  Drive locations, observed counters and recorded validation-selection entries.
  Selection entries reflect the available supervisor ledger, not a claim of
  complete event-level compute accounting.
- Reports below are **byte-identical copies** of the downloaded research reports.
  Their `partial_single_seed` evidence labels and null gate fields are retained.
  They include per-world observations for subsequent aggregate analysis.
- Final checkpoint archives remain on owner-accessible Google Drive at
  `MyDrive/trashpanda/pr-79/seed-{0,1,2}/boundary-11-00000.tar.gz`; they are not
  public Git payloads. Hashes establish integrity, not public availability.

| Seed | Report | SHA-256 |
| --- | --- | --- |
| 0 | [seed-0-report.json](seed-0-report.json) | `23cdd62fa2e1a1b45a020daa861588e2171eb59e13492f3e8061a49da803747f` |
| 1 | [seed-1-report.json](seed-1-report.json) | `651c70a2ee04bb45db03f797cad19ef10cb6a32a59ad2317f0f614869ad61921` |
| 2 | [seed-2-report.json](seed-2-report.json) | `f4c0eb3f0f98e3c4c239c0cccf362407ecfcbaa6f515aa43aadf590e8f0b32fa` |

## Descriptive results, not a finished comparative study

| Observation | Three-seed result | Interpretation |
| --- | --- | --- |
| In-range task accuracy across four language directions | 64.67%, 66.33%, 68.67%; mean **66.56%** | Useful initial behavior; below the arbitrary historical 80%, with no matched baseline yet |
| Full-test four-direction accuracy | **55.60%** mean | Different/harder cohort; do not conflate with the in-range headline |
| Replacement degradation | Encoder **2.67 pp**, decoder **0.25 pp**, core **1.17 pp** | Directionally encouraging compatibility against frozen anchors, not a general independence claim |
| EN→EN fixed-8 accuracy with / without memory | **55.75% / 55.75%** | Normal access did not demonstrate useful memory dependence |
| Memory-task reads / post-update fact accuracy / episodic gain | **0 reads / 0% / 0 pp**, all seeds | Concrete current-system bottleneck to diagnose; not proof the architecture cannot work |
| Missing-evidence unknown accuracy | **100%** | All memory query rows emit unknown, including present-evidence cases; not calibrated abstention evidence |
| Forced oracle retrieval EN→EN accuracy | **64.42%** | Changes both read activation and record selection; those causes must be separated |
| Structured input scaffold → English output | **73.25%**, vs learned English input **55.75%** | Frontend alignment/generalization is a useful next diagnostic target |
| Adaptive steps / accuracy | **68.97% fewer iterations**, **8.17 pp accuracy loss** | Interesting tradeoff, not yet a useful quality-preserving compute result; iterations are not latency |
| Adaptive cap exhaustion | **21.08%** | Errors cannot all be attributed to stopping too early |
| Input/answer shuffle degradation | **55.33 pp** each | Useful causal-use evidence on these tasks, not general reasoning proof |

These means do not include formal cross-seed/world-grouped confidence intervals.
The dataset is episode-weighted (memory worlds contain two episodes), and depth
and held-out paraphrase effects are not fully counterbalanced. Detailed task,
operation and stratum analysis is required before stronger conclusions.

Training-step timers sum to **4.249 hours**; evaluation timers sum to about
**21.42 minutes**. Neither figure is total allocated GPU time or utilization.
Setup, validation, checkpointing, transfers and interruptions add overhead.
The Colab session was released after all reports were copied and verified.

## What follows

- **#80:** isolate memory read control, retrieval ranking and use of supplied evidence.
- **#81:** separate frontend alignment, depth and paraphrase effects with versioned
  diagnostic fixtures; preserve M1 data.
- **#82:** diagnose adaptive calibration, cap exhaustion and the value of recurrence.
- **#77:** matched causal-LM baselines, formal aggregate uncertainty and full
  cost/FLOPs accounting. Initial report publication is now delivered; those
  outstanding requirements are not waived by milestone framing.
- **#70–#76 and #78:** requirement-level engineering audit on the shared feature
  branch. Close verified items with evidence; do not blanket-close the queue.

No new experiment or GPU allocation was performed for this documentation/audit
update. The first audit group (#70–#72) passed 27 targeted CPU tests; the broader
cognition/Drive suite passed 51 tests with one CUDA-dependent skip. See the
linked audit for exact commands, scope and remaining checks.
