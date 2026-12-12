# Evaluation recovery: exact FLOPs serialization

**Resolved:** the repaired GPU run completed all 15 reports and exited0; collection
and hashes were verified before release. See [completed results](RESULTS.md).
The account below preserves the state and diagnosis at the time of repair.

## Verified state (2026-12-12)

All six training trajectories completed. An inspection-only CPU session verified
all six final Drive archive hashes and receipts, extracted only JSON state
metadata, and checked the frozen plan-v2 identity. Final update counts:

| Seed | Retrieval | No retrieval |
|---|---:|---:|
| 0 | 43,200 | 43,800 |
| 1 | 44,100 | 44,000 |
| 2 | 44,000 | 44,100 |

No checkpoint binaries were downloaded locally. Only one baseline report was
present: `seed-0-True-parameter.json`, SHA-256
`49bad19da3783869be7fef34ad39176705175011824549e4ac260f1657f0b927`.
The full comparison remains incomplete.

A subsequent evaluation-only T4 restored every completed trajectory, reused that
report, and failed while writing the next report:

```
ProvenanceError: integer outside JSON interoperability range at $.cost.training_flops
```

The error log was verified on Drive and downloaded (SHA-256
`b7862e276c24fb708377aca76185b64cadb39d8cf80fc42b5609f3c37f40d7d6`).
The T4 was released; zero active assignments and 0.00 units/hour were confirmed.
The original overnight worker's exit log was not recovered, so the cause of its
stop is not independently established by this later reproduction.

## Serialization-only repair

The frozen native estimate is 256,462,258,176 FLOPs/update. Multiplying by a
wall-budget endpoint exceeds the canonical serializer's integer limit (2^53).
These particular totals nevertheless have exact binary64 representations.

[`scripts/cognition_evaluation_resume.py`](../../../scripts/cognition_evaluation_resume.py)
wraps the unchanged driver. It converts **only** an oversized baseline
`cost.training_flops` integer to a float, and only if converting it back to an
integer recovers the original value exactly. It rejects rounding or overflow.
All smaller totals and existing reports remain byte-for-byte unchanged. The
shared provenance serializer is not weakened.

This is a JSON representation repair, not a methodological amendment. Frozen
source hashes and plan-v2 identity, models, data, selection, observations, budgets
and arithmetic remain unchanged. The new orchestration wrapper must be recorded
as additional executed source when reporting the recovery run.

The wrapper also refuses missing/incomplete or incompatible trajectories, disables
the native training entry point, restores strict deterministic seeding, and reuses
only receipt-verified existing reports. Cost profiling still performs the frozen
forward/backward measurements; it does not resume optimizer training.

Use the original invocation and arguments from [README.md](README.md), replacing
`-m scripts.cognition_baselines` with `-m scripts.cognition_evaluation_resume` and
supplying a newly authorized bounded deadline. Do not change the frozen plan or
retrain. Regression tests are in
[`tests/test_cognition_evaluation_resume.py`](../../../tests/test_cognition_evaluation_resume.py).
GPU recovery and a complete aggregate are still required before closing #77.
