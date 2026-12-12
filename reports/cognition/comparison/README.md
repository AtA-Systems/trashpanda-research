# Comparison execution evidence

The three-seed research comparison is **complete**. Read the
[comparative results and limitations](RESULTS.md),
[machine-readable aggregate](aggregate/report.json), and
[verified completion manifest](execution/complete.json).

All six trajectories, 12 baseline reports and 3 modular cost reports completed;
GPU release was verified. Evaluation and aggregation needed JSON-only repairs,
not retraining or methodological changes. The modular model did not outperform
the retrieval-enabled causal LM on this benchmark. The launch details below and
[evaluation recovery notes](evaluation-recovery.md) are historical.

- Frozen initial plan: [`../comparison-plan.json`](../comparison-plan.json).
- Active amendment: [`../comparison-plan-v2.json`](../comparison-plan-v2.json),
  SHA-256 `2f046021bb7d0cb16548536aa1999bafa89ee2b83b68cab125c29187acb30e5c`.
- Executed source: `627f801b312e962c3894ddbd172cace11a2dba56`.
- Original modular execution clock: [`m1-cost-ledger.json`](m1-cost-ledger.json).
- Initial pilot: [`preflight.json`](preflight.json), preserved but superseded:
  native deterministic mode was warning-only and emitted a CUDA warning.
- Strict pilot: [`preflight-v2.json`](preflight-v2.json). T4, Torch2.14.1+cu130,
  deterministic algorithms enabled, warning-only disabled. Fresh-process
  four-update vs two/save/Drive/reload/two parity passed at rtol1e-5, atol1e-6,
  including optimizer, scheduler, RNG and sampler. Receipt-verified report hash:
  `3d855fd2087ccc9d2a8eb225fd686dd13c253957bf5de1d169c515de90d5dfb1`.

The seed-97 pilot is not a baseline result. Its 100-update training clock was
12.5803 seconds and validation0.9703 seconds. These estimate throughput only;
allocation, setup, exports, Drive publication and final evaluation are separate.
The native dense/attention estimate was 256,462,258,176 FLOPs per update with the
explicit exclusions in the pilot report.

Verification for the strict source: **274 CPU-suite tests passed, 2 GPU skips**;
**1 CUDA integration test passed** on the T4. It exercised all cognition stages,
checkpoint/reload, optimizer-device parity and exported execution. The separate
native-LM/Drive pilot above also passed.

## Active invocation

From `/content/trashpanda`, with `PYTHONPATH=src:.`, `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and offline HF settings:

```sh
python -u -m scripts.cognition_baselines \
  --plan reports/cognition/comparison-plan-v2.json \
  --plan-sha256 2f046021bb7d0cb16548536aa1999bafa89ee2b83b68cab125c29187acb30e5c \
  --preflight /content/drive/MyDrive/trashpanda/pr-79-comparisons/preflight-v2/preflight.json \
  --root /content/tp77-comparisons/study-v2 \
  --drive /content/drive/MyDrive/trashpanda/pr-79-comparisons/study-v2 \
  --deadline 1797060286.492609
```

Started 2026-12-11 19:37 UTC. The allocation hard deadline is
**2026-12-12 07:24:46 UTC**. All three original reference archives were verified
before training. Seed0 retrieval reached600 updates at the first recorded poll;
its first100-update archive was verified on Drive (SHA-256
`3bf5f36471df542013241ed05c1b5e547ec6b6830d03d9299e61f8a89ff7656b`).

The worker runs detached; a bounded local monitor observes without resubmitting
training. On exit it verifies/preserves continuation, copies only reports and logs
(not checkpoint binaries), and releases only the owned runtime after verification.
The separate endpoint-scoped watchdog enforces the allocation ceiling. If the cap
interrupts completion, report partial evidence honestly and resume only with an
authorized budget. #77 stays open and PR #79 stays draft pending actual comparative
results and review.
