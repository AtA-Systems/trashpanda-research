# 14A-P2 · T4 throughput pilot

[Milestone 2 #100](https://github.com/AtA-Systems/trashpanda/issues/100) · [P1](../../reports/cognition/e14a/p1.md). P1 peak allocation was 426.6 MiB. This is not a GPU utilization measure. Does a larger batch reduce seconds per example? Can two independent fits share a device without changing updates? Can generated validation run faster without changing answers?

## Boundary

One approved T4 attempt, 3,600 seconds including provisioning and verified release. Start the non-resettable controller clock before allocation. Require successful noninteractive storage probe, correct hardware and pinned source. Terminate work by minute 55 with independent shutdown guard, stop on completion or failure, no repeat, upgrade or additional assignment. No real data, manifests, historical weights, tuning, quality scoring or durable checkpoints. Retain only timings, memory, output agreement, hashes and environment. This does not change the batch-16 study design.

Research baseline `2510978ce16f9c6667c35f3036c84121ace69354`, software `f90a4261c8c8f9723967ab5fec7432af5340a151`. Worker: `python -m scripts.e14_scale --approved-t4-deadline UNIX_CUTOFF`, `PYTHONPATH=src:.`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, OMP/MKL threads 1, offline. Deterministic FP32, math SDPA, AdamW as P1. Abort on nonfinite updates, identity drift in input bundle, incomplete transfer or timeout. Record OOM on a larger cell as infeasible and continue to other cells without retry. No imputation. No inference from accuracy.

## Fixed schedule

In order prefix, S, J, J0, M, M+. Training sizes 16, 64, 128, 256, 512 ascending. Each cell starts fresh. Synthetic model seeds 14500 + lane, example RNG 14600 + 100 × lane + step (0–19). Draw balanced A/B pairs from the same four tasks; cycle EN→EN, EN→ES, ES→EN, ES→ES. Four warmups then 16 timed synchronized updates. Include sampling, tokenization, clipping and optimizer. Collect peak allocated and reserved bytes, excluding context overhead. Compare aggregate rows/s vs same-session 16. Project fixed-row work, not fixed updates. Do not interpret fractional rescaling as valid new endpoints.

Then compare two batch-16 lanes serially and concurrently (separate threads, CUDA streams, weights and optimizers; synchronize both each round). Compare aggregate throughput and final model/optimizer fingerprints for both lanes. Reject sharing if any mismatch. Maximum 1,080 synthetic optimizer updates including warmup across all 42 training cells.

After each text arm, freshly initialize and evaluate the same five sizes on untuned synthetic weights, not the throughput updates. Seed 14800, 128 synthetic quartets per task, all four directions, 8,192 generated answers per cell after one warmup per direction. Include rendering, greedy decoding to EOS or eight tokens, no cache, string conversion; exclude panel construction, losses and scoring. No gold input or solver in generation. Compare each output and exhaustion flag to size 16 within arm. Report discrepancies, never assess correctness. Prefer a common faster size with zero observed differences; require recheck on fitted validation weights before adoption. All generation is synthetic and may run longer than on learned phrases. Single-device fixed order; no variability claims across sessions.

## Decision

Keep batch 16 as training reference unless an independently reviewed schedule preserves exposure and FLOP tolerances, routed opportunities and learning quality. Use measured times to prioritize larger-batch candidates, not to select a recipe. Estimate P1 validation overhead at fixed evaluation cadence separately. Report limitations and new approvals required before any further work.
