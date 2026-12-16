# 14A-P3 · Paired validation speed check

[Issue #100](https://github.com/AtA-Systems/trashpanda/issues/100) · [P2](../../reports/cognition/e14a/p2.md). Research baseline `3e996a68166b2b11ad634dd02156c0d115485a5a`; software `f90a4261c8c8f9723967ab5fec7432af5340a151`. CPU preflight followed by the [14A calibration gates](cognition-e14a-run.md). The latter governs allocation and release. No training, manifests, test outcomes, weights from prior fits or data-dependent selection.

## Method

Use unchanged P2 synthetic panel seed 14800, model seed 14500, one fresh evaluation model per arm S/J/J0/M/M+, one CPU thread, deterministic FP32 and math SDPA. Compare the P2 per-route implementation with a shared-source modular pass or native LM key/value caching. Always compare all four directions including row order, exact text and exhaustion, not just a parsed ID. No accuracy scoring. LM grouping uses only prompt lengths. Reset each cache for each equal-length chunk, source and destination. Modular sharing is confined to two destination requests on the same input, model and source. Do not charge this panel optimization to single-answer inference or skip any logical path.

Warm once on each path, then measure baseline, optimized, optimized, baseline with wall clock (synchronize on GPU). Include rendering and string conversion, not panel/model construction. Report both samples, ratio of mean times and GPU peak allocated bytes if applicable. Stop on any output mismatch, nonfinite values, invalid cache, timeout or resource failure. Numerical changes can affect near-ties. Require parity again on learned validation snapshots before production adoption; no claims about fitted weights from this check.

CPU: first 64 synthetic rows per route, maximum batch 64, all tasks and directions. `PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m scripts.e14_validation`. No downloads or external storage.

## T4 verification within the calibration allocation

One T4 at a time. Up to 25 minutes of worker time within the overall 14A limit. Preflight storage probe, verify pinned bundle and hardware, start immutable clock before allocation; independent shutdown guard. Cut off work at minute 25, retain the device only to proceed to the next approved gate. No repetition of a completed pilot. Use the same worker with CUDA enabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `--approved-t4-deadline UNIX_CUTOFF`. Full 2,048 synthetic inputs per route, max batch 512, warmup on 512 per route. Across five arms, 163,840 timed answers plus 20,480 warmups. No training updates, tuning or durable checkpoints. Retain timing and parity evidence only. Use measured absolute seconds per panel with P2 counts, not CPU ratios. Publish failures too. The goal is to estimate generation cost, not change the number of checks.
